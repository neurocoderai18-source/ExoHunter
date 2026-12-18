"""Train small models. Fit transformations and weights on train only."""

import json, time, hashlib, joblib
from pathlib import Path
import torch
from torch import nn
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
from .models import TransitNet, restore
from .evaluate import metrics, threshold, uncertainty, bootstrap
from .photometry import NAMES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (7, 19, 41, 67, 101)
MODES = ("logistic", "forest", "mlp", "global", "local", "dual")
OUT = Path("results")
CACHE = Path("models")
torch.set_num_threads(2)


def arrays(df):
    def load(event):
        with np.load(f"data/processed/{event}.npz") as z:
            return z["g"], z["l"]

    g, l = zip(*(load(e) for e in df.event))
    return torch.tensor(np.stack(g)), torch.tensor(np.stack(l))


def classic(mode, seed):
    model = {
        "logistic": LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=seed
        ),
        "forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=seed,
        ),
        "mlp": MLPClassifier((32, 16), alpha=0.01, max_iter=1000, random_state=seed),
    }[mode]
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.arcsinh),
        StandardScaler(),
        model,
    )


def fit_net(mode, seed, g, l, y, tr, va, path, epochs=60):
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    net = TransitNet(mode).to(DEVICE)
    target = torch.tensor(y, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    w = (1 - y[tr].mean()) / y[tr].mean()
    loss = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(w, dtype=torch.float32, device=DEVICE)
    )
    rng = np.random.default_rng(seed)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for batch in np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / 32))):
            opt.zero_grad()
            cost = loss(net(g[batch], l[batch]), target[batch])
            cost.backward()
            opt.step()
            total += cost.item() * len(batch)
        net.eval()
        with torch.no_grad():
            v = loss(net(g[va], l[va]), target[va]).item()
        history.append(
            dict(mode=mode, seed=seed, epoch=epoch + 1, train=total / len(tr), val=v)
        )
        if v < best - 1e-5:
            best, at = v, epoch
            torch.save(net.state_dict(), path)
        if epoch - at >= 9:
            break
    return history


def run(seeds=SEEDS, reuse=False, pilot=False):
    df = pd.read_csv("scratch/pilot_split.csv" if pilot else "data/split_manifest.csv")
    assert not df.duplicated(["mission", "host"]).any()
    y = df.label.to_numpy()
    idx = lambda part: np.flatnonzero(df.split == part)
    tr, va = idx("train"), idx("val")
    X = df[NAMES].to_numpy()
    g, l = (a.to(DEVICE) for a in arrays(df))
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(__file__).with_name("models.py").read_bytes()
        + str(pilot).encode()
        + df.to_csv(index=False).encode()
        + g.cpu().numpy().tobytes()
        + l.cpu().numpy().tobytes()
    ).hexdigest()[:12]
    folder = CACHE / key
    folder.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    histories, bench, scores, forecasts, intervals = [], [], [], [], []
    with threadpool_limits(limits=2):
        for mode in MODES:
            predictions = []
            cnn = mode in MODES[3:]
            for seed in seeds:
                path = folder / (f"{mode}-{seed}" + (".pt" if cnn else ".joblib"))
                log = path.with_suffix(".json")
                if not (reuse and path.exists() and log.exists()):
                    if DEVICE == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    if cnn:
                        history = fit_net(
                            mode, seed, g, l, y, tr, va, path, 3 if pilot else 60
                        )
                    else:
                        history = []
                        model = classic(mode, seed).fit(X[tr], y[tr])
                        joblib.dump(model, path, compress=3)
                    record = dict(
                        model=mode,
                        seed=seed,
                        seconds=time.perf_counter() - start,
                        bytes=path.stat().st_size,
                        device=DEVICE if cnn else "cpu",
                        peak_mb=(
                            torch.cuda.max_memory_allocated() / 1e6
                            if cnn and DEVICE == "cuda"
                            else 0
                        ),
                    )
                    log.write_text(json.dumps([record, history]))
                record, history = json.loads(log.read_text())
                histories += history
                if cnn:
                    model = restore(path, mode, DEVICE)
                    record["parameters"] = sum(p.numel() for p in model.parameters())

                    def infer():
                        return model(g, l).sigmoid().cpu().numpy()

                else:
                    model = joblib.load(path)
                    clf = model[-1]
                    record["parameters"] = (
                        sum(a.size for a in clf.coefs_ + clf.intercepts_)
                        if mode == "mlp"
                        else (clf.coef_.size + 1 if mode == "logistic" else None)
                    )

                    def infer():
                        return model.predict_proba(X)[:, 1]

                with torch.inference_mode():
                    p = infer()
                    tic = time.perf_counter()
                    for _ in range(10):
                        infer()
                    sec = (time.perf_counter() - tic) / 10
                record.update(batch_ms=sec * 1000, per_second=len(y) / sec)
                bench.append(record)
                predictions.append(p)
                print(mode, seed, round(record["seconds"], 2), flush=True)
            if pilot:
                continue
            matrix = np.stack(predictions)
            mean = matrix.mean(axis=0)
            cut = threshold(y[va], mean[va])
            pred = df[["event", "host", "mission", "split", "label"]].copy()
            for name, values in uncertainty(matrix, cut).items():
                pred[name] = values
            pred["model"] = mode
            for seed, p in zip(seeds, predictions):
                pred[f"s{seed}"] = p
            forecasts.append(pred)
            for split in ["test", "external"]:
                ix = idx(split)
                for seed, p in [*zip(seeds, predictions), ("ensemble", mean)]:
                    c = cut if seed == "ensemble" else threshold(y[va], p[va])
                    scores.append(
                        dict(
                            model=mode,
                            seed=seed,
                            split=split,
                            **metrics(y[ix], p[ix], c),
                        )
                    )
                if mode in ("dual", "forest"):
                    low, high = bootstrap(y[ix], mean[ix], cut, df.host.to_numpy()[ix])
                    intervals.append(
                        dict(
                            model=mode,
                            split=split,
                            acc_low=low[0],
                            acc_high=high[0],
                            pr_low=low[1],
                            pr_high=high[1],
                        )
                    )
    if pilot:
        return
    for name, rows in [
        ("history", histories),
        ("benchmark", bench),
        ("metrics", scores),
        ("intervals", intervals),
    ]:
        pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)
    pd.concat(forecasts).to_csv(OUT / "predictions.csv", index=False)
    (OUT / "run.json").write_text(
        json.dumps(
            dict(
                folder=folder.as_posix(),
                seeds=seeds,
                device=DEVICE,
                torch=torch.__version__,
            ),
            indent=2,
        )
    )
    torch.save(
        [restore(folder / f"dual-{s}.pt").state_dict() for s in seeds], OUT / "demo.pt"
    )


def ensemble():
    nets = []
    for state in torch.load(OUT / "demo.pt", map_location="cpu", weights_only=True):
        net = TransitNet()
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets


@torch.inference_mode()
def predict(nets, g, l):
    return torch.stack([m(g, l).sigmoid() for m in nets]).float().cpu().numpy()
