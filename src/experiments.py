"""Independent period search and diagnostics for a locked Kepler model."""

from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve
from .photometry import clean, phase, views, read_fits
from .search import blind_search, compare
from .train import OUT, DEVICE, predict, ensemble


def curve(event):
    with np.load(f"data/processed/{event}.npz") as z:
        return dict(z)


def searches(df):
    records = []
    folder = Path("data/processed")
    for r in df.query("split=='test'").itertuples():
        a = curve(r.event)
        path = folder / (r.event + "-bls.npz")
        if path.exists() and np.load(path)["key"] == a["key"]:
            peaks = json.loads(str(np.load(path)["peaks"]))
        else:
            peaks, p, power = blind_search(a["t"], a["y"])
            np.savez_compressed(
                path, key=a["key"], period=p, power=power, peaks=json.dumps(peaks)
            )
        # Catalogue comparisons begin only after ordering peaks.
        for rank, peak in enumerate(peaks or [dict(period=np.nan)], 1):
            records.append(
                dict(
                    event=r.event,
                    host=r.host,
                    label=r.label,
                    catalogue=r.period,
                    rank=rank,
                    error=abs(peak["period"] / r.period - 1),
                    result=compare(peak["period"], r.period),
                    **peak,
                )
            )
    pd.DataFrame(records).to_csv(OUT / "search.csv", index=False)


def inject(t, f, period, epoch, hours, ppm):
    # Uniform surface brightness. Approximate contact ramps and integrate
    # seven evenly spaced subexposures over a Kepler long cadence.
    width = hours / 24
    ingress = np.clip(np.sqrt(ppm / 1e6), 0.07, 0.25)
    offsets = np.arange(-3, 4) * 0.020433 / 7
    distance = abs(phase(t[:, None] + offsets, period, epoch)) * period
    profile = np.clip((0.5 - distance / width) / ingress, 0, 1).mean(axis=1)
    return f * (1 - profile * ppm / 1e6)


def backgrounds(df):
    path = Path("data/masks.csv")
    selected = df.query("split=='test' and label==1").sort_values("host").head(30)
    if not path.exists() or not set(selected.host) <= set(pd.read_csv(path).kepid):
        koi = pd.read_csv("data/raw/cumulative.csv")
        koi[koi.kepid.isin(selected.host)][
            ["kepid", "koi_period", "koi_time0bk", "koi_duration"]
        ].to_csv(path, index=False)
    masks = pd.read_csv(path)
    for r in selected.itertuples():
        t, f, e, q = read_fits("data/raw/" + r.product, "Kepler")
        keep = np.ones(len(t), bool)
        for m in masks[masks.kepid == r.host].dropna().itertuples():
            keep &= (
                abs(phase(t, m.koi_period, m.koi_time0bk)) * m.koi_period * 24
                > m.koi_duration
            )
        if keep.sum() > 1000:
            yield r, t[keep], f[keep], e[keep], q[keep]


def injections(df, nets, cut):
    rng = np.random.default_rng(413)
    records, gs, ls = [], [], []
    for i, (r, t, f, e, q) in enumerate(backgrounds(df)):
        if i == 0:
            np.savez_compressed(
                OUT / "background.npz", t=t, f=f, e=e, q=q, event=r.event
            )
        for period, hours in [(1.7, 2), (4.3, 3), (8.1, 4)]:
            epoch = np.nanmin(t) + rng.uniform(0, period)
            for added in [0, 300]:
                noisy = f + rng.normal(size=len(f)) * np.nanmedian(f) * added * 1e-6
                for ppm in [0, 50, 100, 200, 500, 1000, 2500, 5000]:
                    a = clean(t, inject(t, noisy, period, epoch, hours, ppm), e, q)
                    g, l = views(a["t"], a["y"], period, epoch, hours)
                    noise = 1.4826 * np.median(abs(a["y"] - np.median(a["y"])))
                    n = (
                        abs(phase(a["t"], period, epoch)) * period * 24 < hours / 2
                    ).sum()
                    records.append(
                        dict(
                            event=r.event,
                            host=r.host,
                            ppm=ppm,
                            added=added,
                            period=period,
                            hours=hours,
                            epoch=epoch,
                            snr=ppm * 1e-6 * np.sqrt(n) / noise,
                            noise=noise,
                        )
                    )
                    gs.append(g)
                    ls.append(l)
    g, l = torch.tensor(np.stack(gs)), torch.tensor(np.stack(ls))
    d = pd.DataFrame(records)
    d["score"] = predict(nets, g, l).mean(0)
    d["positive"] = d.score >= cut
    d.to_csv(OUT / "injections.csv", index=False)
    p, r, thr = precision_recall_curve(d.ppm > 0, d.score)
    pd.DataFrame(dict(precision=p, recall=r, cut=np.r_[thr, np.nan])).to_csv(
        OUT / "injection_pr.csv", index=False
    )
    weak = d.ppm.between(1, 200).to_numpy()
    return g[weak], l[weak]


def occlusion(nets, g, l):
    """Flatten observed bins to continuum without changing occupancy."""
    base = predict(nets, g, l).mean(0)
    result = []
    for branch, width in [(0, 13), (1, 5)]:
        inputs = [g, l]
        effects = []
        for i in range(0, inputs[branch].shape[-1], width):
            pair = [a.clone() for a in inputs]
            pair[branch][:, 0, i : i + width] = 0
            effects.append(base - predict(nets, *pair).mean(0))
        result.append(
            np.repeat(np.stack(effects, 1), width, axis=1)[
                :, : inputs[branch].shape[-1]
            ]
        )
    return result


@torch.inference_mode()
def compression(g, l, weak, y, cut):
    if DEVICE != "cuda":
        return
    records = []
    for dtype in (torch.float32, torch.float16):
        nets = [m.to(device=DEVICE, dtype=dtype) for m in ensemble()]
        a, b = (x.to(device=DEVICE, dtype=dtype) for x in (g, l))
        w = [x.to(device=DEVICE, dtype=dtype) for x in weak]

        def score(x, z):
            return torch.stack([m(x, z).sigmoid().float() for m in nets]).mean(0)

        for _ in range(10):
            score(a, b)
        torch.cuda.synchronize()
        times = []
        for _ in range(40):
            start = perf_counter()
            prob = score(a, b)
            torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1000)
        pred = prob.cpu().numpy() >= cut
        wp = score(*w).cpu().numpy() >= cut
        if dtype == torch.float32:
            base, base_w = pred, wp
        records.append(
            dict(
                dtype=str(dtype),
                device=torch.cuda.get_device_name(),
                batch=len(y),
                bytes=sum(
                    p.numel() * p.element_size() for m in nets for p in m.parameters()
                ),
                ms=np.median(times),
                accuracy=np.mean(pred == y),
                agreement=np.mean(pred == base),
                weak_n=len(wp),
                weak_recall=wp.mean(),
                weak_agreement=np.mean(wp == base_w),
            )
        )
    pd.DataFrame(records).to_csv(OUT / "compression.csv", index=False)


def analyze():
    from .train import arrays

    df = pd.read_csv("data/split_manifest.csv")
    test = df.query("split=='test'")
    cut = (
        pd.read_csv(OUT / "metrics.csv")
        .query("model=='dual' and seed=='ensemble' and split=='test'")
        .threshold.item()
    )
    nets = ensemble()
    g, l = arrays(test)
    ag, al = occlusion(nets, g, l)
    np.savez_compressed(
        OUT / "occlusion.npz", events=test.event.to_numpy(str), g=ag, l=al
    )
    weak = injections(df, nets, cut)
    compression(g, l, weak, test.label.to_numpy(), cut)
    d = (
        pd.read_csv(OUT / "predictions.csv")
        .query("model=='dual' and split in ['test','external']")
        .copy()
    )
    d["wrong"] = d.prediction != d.label
    d = d.sort_values("confidence", ascending=False)
    d["coverage"] = d.groupby("split").cumcount() + 1
    d["risk"] = d.groupby("split").wrong.cumsum() / d.coverage
    d["coverage"] /= d.groupby("split").event.transform("size")
    d.to_csv(OUT / "risk.csv", index=False)
    searches(df)
    # Demo uses one strong confirmed signal, one false positive and both TESS classes.
    demos = []
    for part in ["test", "external", "explore"]:
        for _, group in df[df.split == part].groupby("label"):
            row = group.sort_values("snr", ascending=False).iloc[0]
            a = curve(row.event)
            t, f, _, _ = read_fits("data/raw/" + row["product"], row.mission)
            data = dict(**a, time=t, flux=f)
            if part == "test":
                with np.load(f"data/processed/{row.event}-bls.npz") as b:
                    data.update(period=b["period"], power=b["power"])
            np.savez_compressed(OUT / (row.event + ".npz"), **data)
            demos.append(row.event)
    (OUT / "demo.json").write_text(json.dumps(demos))
