"""Replay fixed checkpoints and compare numerical representations on identical inputs."""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.photometry import NAMES, features
from src.train import classic, ensemble, SEEDS, DEVICE
from src.evaluate import metrics
from .cohort import WORK, OUT
from .precision import convert, scores, MODES
from .statistics import host_mean, paired, reliability, CUT


def batch(df):
    g, l = [], []
    for r in df.itertuples():
        path = (
            WORK / (r.key + ".npz")
            if isinstance(r.key, str)
            else Path("data/processed") / (r.event + ".npz")
        )
        with np.load(path) as z:
            g.append(z["g"])
            l.append(z["l"])
    return np.stack(g), np.stack(l)


def data():
    old = pd.read_csv(OUT / "audit.csv").query("role in ['test','external']")
    kepler = pd.read_csv(OUT / "kepler_panel.csv")
    # Save catalogue depth separately for an exploratory weak subgroup.
    meta = pd.read_csv("data/v2/kepler.csv").drop_duplicates("event")[["event", "ppm"]]
    kepler = kepler.merge(meta, on="event")
    tess = pd.read_csv(OUT / "tess_panel.csv")
    real = pd.concat([old, kepler, tess], ignore_index=True)
    one = real[real.quarters.fillna(1) == 1]
    assert one.host.is_unique
    g, l = batch(real)
    flags = real.role == "fresh"
    real.loc[flags, "role"] = "windows_" + real.loc[flags, "quarters"].astype(
        int
    ).astype(str)
    synthetic = pd.read_csv(OUT / "physical.csv")
    sg, sl = [], []
    for host in synthetic.host.unique():
        with np.load(WORK / f"physical-{host}.npz") as z:
            assert len(z["g"]) == 21
            sg.append(z["g"])
            sl.append(z["l"])
    synthetic["role"] = "injection"
    merged = pd.concat([real, synthetic], ignore_index=True)
    return (
        merged,
        torch.tensor(np.concatenate([g, *sg])),
        torch.tensor(np.concatenate([l, *sl])),
    )


def score_experiment(df, g, l):
    original = ensemble()
    detail = []
    runtime = []
    test = df.role == "test"
    ref = None
    for mode in MODES:
        if mode == "FP16" and DEVICE != "cuda":
            continue
        nets, stats = convert(original, mode)
        nets = [net.to(DEVICE) for net in nets]
        typ = torch.float16 if mode == "FP16" else torch.float32
        x, z = g.to(DEVICE, typ), l.to(DEVICE, typ)
        matrix = scores(nets, x, z).cpu().numpy()
        p = matrix.mean(0)
        if ref is None:
            ref = p
        frame = df.copy()
        frame["mode"] = mode
        frame["score"] = p
        frame["sd"] = matrix.std(0)
        for s, col in zip(SEEDS, matrix):
            frame[f"s{s}"] = col
        frame["positive"] = p >= CUT
        frame["agreement"] = (ref >= CUT) == (p >= CUT)
        frame["shift"] = p - ref
        frame["confidence_shift"] = abs(p - 0.5) - abs(ref - 0.5)
        detail.append(frame)
        indices = np.flatnonzero(test)
        a, b = x[indices], z[indices]

        def sync():
            if DEVICE == "cuda":
                torch.cuda.synchronize()

        for _ in range(10):
            scores(nets, a, b)
        sync()
        times = []
        for _ in range(50):
            tic = time.perf_counter()
            scores(nets, a, b)
            sync()
            times.append(1000 * (time.perf_counter() - tic))
        runtime.append(
            dict(
                mode=mode,
                device=DEVICE,
                batch=len(a),
                ms=np.median(times),
                execution=(
                    "native half inputs and weights" if mode == "FP16" else "float32"
                ),
                **stats,
            )
        )
    pd.DataFrame(runtime).to_csv(OUT / "runtime.csv", index=False)
    result = pd.concat(detail, ignore_index=True)
    result.to_csv(OUT / "scores.csv", index=False)
    return result


def compare_precision(scores_df):
    rows, paired_diffs, trials = [], [], []
    sim = scores_df[scores_df.role == "injection"]
    for mode, group in scores_df.groupby("mode", sort=False):
        d = group[group.role == "injection"]
        for name, subset in [
            ("weak", d[d.ppm.between(1, 200)]),
            ("strong", d[d.ppm >= 500]),
            ("control", d[d.ppm == 0]),
            *[(str(int(k)), part) for k, part in d.groupby("ppm")],
            *[
                (r, sub)
                for r, sub in group[
                    ~group.role.isin(["injection", "calibration"])
                ].groupby("role")
            ],
        ]:
            is_sim = subset.role.iloc[0] == "injection"
            values = subset.positive if is_sim else subset.positive == subset.label
            rows.append(
                dict(
                    mode=mode,
                    group=name,
                    n=len(subset),
                    quantity="positive rate" if is_sim else "accuracy",
                    agreement=subset.agreement.mean(),
                    abs_shift=subset["shift"].abs().mean(),
                    confidence_shift=subset.confidence_shift.mean(),
                    **host_mean(values, subset.host),
                )
            )
        # Same star, orbital phase, impact parameter and noise for every representation.
        reference = sim[sim["mode"] == "FP32"]
        indexed = lambda x: x.set_index(["host", "period", "ppm"]).positive.astype(int)
        delta = (indexed(d) - indexed(reference)).rename("change").reset_index()
        weak = delta[delta.ppm.between(1, 200)].groupby("host").change.mean()
        strong = delta[delta.ppm >= 500].groupby("host").change.mean()
        for name, x in [
            ("weak", weak),
            ("strong", strong),
            ("weak_minus_strong", weak - strong),
        ]:
            paired_diffs.append(dict(mode=mode, contrast=name, **host_mean(x, x.index)))
    for axis in ["period", "ppm"]:
        ref = sim[sim["mode"] == "FP32"]
        for level, d in ref.groupby(axis):
            if axis == "ppm" and level > 0:
                d = pd.concat([d, ref[ref.ppm == 0]])
            for method in ["blind", "known"]:
                called = d.flag if method == "blind" else d.positive
                recovered = d.recovered if method == "blind" else d.positive
                positive = d.ppm > 0
                success = recovered[positive]
                if not positive.any():
                    success = called
                # Wrong-period triggers count against identification precision.
                trials.append(
                    dict(
                        axis=axis,
                        level=level,
                        method=method,
                        n=len(success),
                        calls=called.sum(),
                        hits=sum(positive & recovered),
                        precision=(
                            sum(positive & recovered) / max(1, called.sum())
                            if positive.any()
                            else np.nan
                        ),
                        control_rate=called[~positive].mean(),
                        **host_mean(success, d.loc[success.index, "host"]),
                    )
                )
    for name, records in [
        ("precision", rows),
        ("contrasts", paired_diffs),
        ("recovery", trials),
    ]:
        pd.DataFrame(records).to_csv(OUT / (name + ".csv"), index=False)


def comparisons(df):
    v1 = pd.read_csv("data/split_manifest.csv")
    tr = v1.query("split=='train'")
    audit = pd.read_csv(OUT / "audit.csv")
    availability = ["points", "global_fill", "local_fill"]
    dev = audit.query("role=='train'")
    null = make_pipeline(StandardScaler(), LogisticRegression()).fit(
        dev[availability], dev.label
    )
    forests = [
        classic("forest", s).fit(tr[NAMES].to_numpy(), tr.label.to_numpy())
        for s in SEEDS
    ]
    replay = pd.read_csv("results/predictions.csv")
    statistics, rows, extra = [], [], []
    for role, d in df.groupby("role"):
        if role == "calibration":
            continue
        assert d.host.is_unique
        y = d.label.to_numpy(int)
        dual = d.score.to_numpy()
        if role in ("test", "external"):
            X = v1.set_index("event").loc[d.event, NAMES].to_numpy()
        else:
            X = []
            for r in d.itertuples():
                with np.load(WORK / (r.key + ".npz")) as z:
                    X.append(features(z["t"], z["y"], r.period, r.epoch, r.hours))
        forest_scores = np.stack([f.predict_proba(X)[:, 1] for f in forests])
        forest = forest_scores.mean(0)
        if role in ("test", "external"):
            for name, p in [("dual", dual), ("forest", forest)]:
                cached = (
                    replay[replay.model == name]
                    .set_index("event")
                    .loc[d.event, "score"]
                )
                np.testing.assert_allclose(cached, p, atol=3e-6)
        for name, matrix, cut in [
            ("dual", d[[f"s{s}" for s in SEEDS]].to_numpy().T, CUT),
            ("forest", forest_scores, 0.64),
        ]:
            for seed, probs in [*zip(SEEDS, matrix), ("ensemble", matrix.mean(0))]:
                rows.append(
                    dict(role=role, model=name, seed=seed, **metrics(y, probs, cut))
                )
        statistics.extend(
            dict(role=role, **record) for record in paired(y, dual, forest)
        )
        extra.append(
            dict(
                role=role,
                availability_auc=roc_auc_score(
                    y, null.predict_proba(d[availability])[:, 1]
                ),
                **host_mean((dual >= CUT) == y, d.host),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "models.csv", index=False)
    pd.DataFrame(statistics).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame(extra).to_csv(OUT / "availability.csv", index=False)


def evaluate():
    df, g, l = data()
    s = score_experiment(df, g, l)
    compare_precision(s)
    real = s[(s["mode"] == "FP32") & (s.role != "injection")].copy()
    reliability(real)
    comparisons(real)


if __name__ == "__main__":
    evaluate()
