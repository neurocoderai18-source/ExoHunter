"""Construct matched panels. Each quarter gets its own photometric baseline."""

from pathlib import Path
from . import CONFIG
import numpy as np
import pandas as pd
from src.photometry import read_fits, clean, views, features, phase
from .search import mad

DATA = Path("data/v2")
OUT = Path("results/v2")
CACHE = Path("data/raw/v2")
WORK = Path("data/processed/v2")
WINDOWS = CONFIG["windows"]


def stitch(curves):
    pairs = sorted(curves, key=lambda c: c["t"][0])
    t = np.concatenate([c["t"] for c in pairs])
    if not (np.diff(t) > 0).all():
        raise ValueError("non-monotonic or overlapping windows")
    return t, np.concatenate([c["y"] for c in pairs])


def summarize(t, y, p, epoch, hours):
    x = features(t, y, p, epoch, hours)
    g, l = views(t, y, p, epoch, hours)
    inside = abs(phase(t, p, epoch)) * p * 24 < hours / 2
    n = len(np.unique(np.rint((t[inside] - epoch) / p)))
    return dict(
        points=len(t),
        days=np.ptp(t),
        noise_ppm=mad(y) * 1e6,
        depth_ppm=x[0] * 1e6,
        snr=x[2],
        global_fill=g[1].mean(),
        local_fill=l[1].mean(),
        in_points=inside.sum(),
        observed=n,
        expected=int(np.floor((t[-1] - epoch) / p) - np.ceil((t[0] - epoch) / p) + 1),
    )


def panel(mission):
    name = "kepler" if mission == "Kepler" else "tess"
    d = pd.read_csv(DATA / (name + ".csv"))
    manifest = pd.read_csv(DATA / (name + "_products.csv"))
    assert len(d) == len(manifest)
    records, log = [], []
    WORK.mkdir(exist_ok=True, parents=True)
    for host, group in d.groupby("host"):
        quarters = {}
        for r in group.itertuples():
            status = manifest.loc[manifest["product"] == r.product, "status"].item()
            record = dict(product=r.product, host=host, window=r.window, reason=status)
            log.append(record)
            if status != "ok":
                continue
            try:
                a = clean(*read_fits(CACHE / r.product, mission))
                coverage = (
                    len(a["t"])
                    * (0.020433 if mission == "Kepler" else 1 / 48)
                    / np.ptp(a["t"])
                )
                record.update(
                    coverage=coverage, points=len(a["t"]), days=np.ptp(a["t"])
                )
                if coverage < CONFIG["minimum_coverage"] or np.ptp(a["t"]) < (
                    65 if mission == "Kepler" else 18
                ):
                    record.update(reason="coverage")
                    continue
                quarters[r.window] = a
            except ValueError as exc:
                record.update(reason=str(exc))
        if len(quarters) != len(group):
            continue
        for windows in WINDOWS if r.role == "fresh" else [tuple(quarters)]:
            t, y = stitch([quarters[q] for q in windows])
            args = t, y, r.period, r.epoch, r.hours
            count = len(windows)
            g, l = views(*args)
            key = f"{r.event}_{count}"
            np.savez_compressed(WORK / (key + ".npz"), t=t, y=y, g=g, l=l)
            records.append(
                dict(
                    event=r.event,
                    host=host,
                    role=r.role,
                    label=r.label,
                    period=r.period,
                    epoch=r.epoch,
                    hours=r.hours,
                    quarters=count,
                    key=key,
                    windows="+".join(map(str, windows)),
                    **summarize(*args),
                )
            )
    pd.DataFrame(log).to_csv(OUT / (name + "_coverage.csv"), index=False)
    result = pd.DataFrame(records)
    print(result.groupby(["role", "quarters", "label"]).size(), flush=True)
    result.to_csv(OUT / (name + "_panel.csv"), index=False)
    return result


def audit():
    from src.catalog import RAW, digest
    from src.nasa_data import parse
    from astropy.io import fits

    d = pd.read_csv("data/split_manifest.csv")
    src = pd.read_csv("data/source_manifest.csv")
    assert not d.duplicated(["mission", "host"]).any()
    for name, mission in [("cumulative", "Kepler"), ("toi", "TESS")]:
        path = RAW / (name + ".csv")
        if path.exists():
            assert digest(path) == src.loc[src["product"] == name, "sha256"].item()
            cat = parse(pd.read_csv(path, dtype={"toi": str}), mission).set_index(
                "event"
            )
        else:
            print(
                "Original TAP bytes unavailable. Checking frozen event records instead:",
                name,
            )
            cat = (
                pd.concat(
                    [
                        pd.read_csv("data/selection.csv"),
                        pd.read_csv(DATA / (mission.lower() + ".csv")),
                    ]
                )
                .drop_duplicates("event")
                .set_index("event")
            )
        for sub in [
            d[d.mission == mission],
            pd.read_csv(DATA / (mission.lower() + ".csv")),
        ]:
            for col in ["host", "label", "period", "epoch", "hours"]:
                np.testing.assert_allclose(
                    cat.loc[sub.event, col], sub[col], atol=1e-7, rtol=1e-10
                )
    for r in src.query("archive=='MAST' and status=='ok'").itertuples():
        path = RAW / r.product
        assert digest(path) == r.sha256
        h = fits.getheader(path)
        assert h["KEPLERID" if r.mission == "Kepler" else "TICID"] == r.host
    rows = []
    for r in d.itertuples():
        with np.load(f"data/processed/{r.event}.npz") as a:
            t, y = a["t"], a["y"]
            summary = summarize(t, y, r.period, r.epoch, r.hours)
            np.testing.assert_allclose(summary["depth_ppm"], r.depth * 1e6, atol=1e-7)
            if r.split in ("test", "external"):
                check = clean(*read_fits(RAW / r.product, r.mission))
                np.testing.assert_allclose(check["y"], y, atol=1e-10)
                for key, value in zip(
                    ["g", "l"], views(t, y, r.period, r.epoch, r.hours)
                ):
                    np.testing.assert_allclose(a[key], value, atol=1e-6)
            trend = a["trend"]
            drift = 1e6 * mad(trend)
            rows.append(
                dict(
                    host=r.host,
                    event=r.event,
                    role=r.split,
                    label=r.label,
                    period=r.period,
                    hours=r.hours,
                    trend_ppm=drift,
                    **summary,
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "audit.csv", index=False)
    peaks = pd.read_csv("results/search.csv")
    confirmed = frame.query("role=='test' and label==1").merge(
        peaks.query("rank==1")[["event", "result", "error"]]
    )
    confirmed["in_top5"] = confirmed.event.isin(peaks.query("result=='direct'").event)
    # Diagnostic flags are nonexclusive associations, not inferred physical causes.
    confirmed["few_cycles"] = confirmed.observed < 3
    confirmed["gaps"] = confirmed.observed < 0.8 * confirmed.expected
    confirmed["low_snr"] = confirmed.snr < 7.1
    confirmed["variable"] = confirmed.trend_ppm > 3 * confirmed.noise_ppm
    confirmed["near_boundary"] = (confirmed.period < 0.63) | (confirmed.period > 11.4)
    confirmed.to_csv(OUT / "failures.csv", index=False)
    print("Verified", len(frame), "V1 events")


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "audit":
        audit()
    else:
        panel(sys.argv[1])
