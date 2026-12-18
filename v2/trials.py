"""CPU searches run without loading torch or CUDA in worker processes."""

from concurrent.futures import ProcessPoolExecutor
import json
from . import CONFIG
import numpy as np
import pandas as pd
from .cohort import WORK, OUT
from .search import assess, mad
from .physics import transit
from src.photometry import views, clean, read_fits, phase


def search_event(item):
    key, truth, count = item
    dest = WORK / (key + ".search.json")
    if dest.exists():
        return json.loads(dest.read_text())
    with np.load(WORK / (key + ".npz")) as a:
        methods = ["standard", "robust", "TLS"] if count == 1 else ["robust"]
        rows = [dict(key=key, **assess(a["t"], a["y"], m, truth)) for m in methods]
    dest.write_text(json.dumps(rows))
    return rows


def background(host, product):
    masks = pd.read_csv("data/masks.csv")
    t, f, e, q = read_fits("data/raw/" + product, "Kepler")
    keep = np.isfinite(t)
    for m in masks[masks.kepid == host].dropna().itertuples():
        keep &= (
            abs(phase(t, m.koi_period, m.koi_time0bk)) * m.koi_period * 24
            > m.koi_duration
        )
    return tuple(x[keep] for x in [t, f, e, q])


def simulate(item):
    host, product = item
    path = WORK / f"physical-{host}.npz"
    if path.exists():
        return
    t, f, e, q = background(host, product)
    rng = np.random.default_rng(host + 821)
    g, l, rows = [], [], []
    for period in CONFIG["period_days"]:
        impact = rng.uniform(0.05, 0.85)
        epoch = t.min() + period * rng.random()
        for ppm in CONFIG["nominal_depth_ppm"]:
            radius = np.sqrt(ppm / 1e6)
            # Controls use the 200 ppm template duration and identical phase.
            signal, duration = transit(
                t, period, epoch, radius or np.sqrt(0.0002), impact
            )
            if ppm == 0:
                signal.fill(1)
            a = clean(t, f * signal, e, q)
            x, y = a["t"], a["y"]
            gv, lv = views(x, y, period, epoch, duration)
            g.append(gv)
            l.append(lv)
            info = assess(x, y, "robust", period)
            rows.append(
                dict(
                    host=host,
                    period=period,
                    epoch=epoch,
                    impact=impact,
                    hours=duration,
                    ppm=ppm,
                    radius=radius,
                    realized_ppm=(1 - signal.min()) * 1e6,
                    noise_ppm=mad(y) * 1e6,
                    **info,
                )
            )
    np.savez_compressed(path, g=g, l=l, records=json.dumps(rows))


def run(workers=CONFIG["workers"]):
    d = pd.read_csv(OUT / "kepler_panel.csv").query("role=='fresh'")
    sample = pd.read_csv("data/split_manifest.csv")
    subset = sample[sample.host.isin(pd.read_csv("data/masks.csv").kepid)].sort_values(
        "host"
    )
    assert (subset.split == "test").all()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        inputs = d[["key", "period", "quarters"]].itertuples(index=False, name=None)
        for i, part in enumerate(pool.map(search_event, inputs), 1):
            rows += part
            if i % 10 == 0:
                print("panel", i, flush=True)
        d.merge(pd.DataFrame(rows), on="key").to_csv(OUT / "blind.csv", index=False)
        for i, _ in enumerate(
            pool.map(
                simulate, subset[["host", "product"]].itertuples(index=False, name=None)
            ),
            1,
        ):
            print("injections", i, flush=True)
    series = []
    for host in subset.host:
        with np.load(WORK / f"physical-{host}.npz") as z:
            series.extend(json.loads(str(z["records"])))
    pd.DataFrame(series).to_csv(OUT / "physical.csv", index=False)


if __name__ == "__main__":
    run()
