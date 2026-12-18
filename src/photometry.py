"""All times are mission-relative days. No fitted population statistics here."""

from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.stats import binned_statistic

REFERENCE = {"Kepler": 2454833, "TESS": 2457000}


def read_fits(path, mission):
    with fits.open(path, memmap=False) as h:
        hdr = h[1].header
        if (
            hdr["TIMESYS"] != "TDB"
            or hdr["BJDREFI"] + hdr.get("BJDREFF", 0) != REFERENCE[mission]
        ):
            raise ValueError("unexpected time reference")
        quality = "SAP_QUALITY" if mission == "Kepler" else "QUALITY"
        return tuple(
            np.array(h[1].data[c], float)
            for c in ["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", quality]
        )


def clean(time, flux, error, quality, window=2.0):
    good = (
        np.isfinite(time)
        & np.isfinite(flux)
        & np.isfinite(error)
        & (quality == 0)
        & (flux > 0)
        & (error > 0)
    )
    t, idx = np.unique(time[good], return_index=True)
    f = flux[good][idx]
    e = error[good][idx]
    if len(t) < 100:
        raise ValueError("too few valid observations")
    # Average occupied TESS intervals to roughly match Kepler integration time.
    if np.median(np.diff(t)) < 0.005:
        groups = np.floor((t - t[0]) * 48).astype(int)
        count = np.bincount(groups)
        ok = count >= 8

        def total(x):
            return np.bincount(groups, x)[ok]

        t, f, e = (
            total(t) / count[ok],
            total(f) / count[ok],
            np.sqrt(total(e**2)) / count[ok],
        )
    scale = np.median(f)
    f, e = f / scale, e / scale
    trend = np.full_like(f, np.nan)
    for seg in np.split(np.arange(len(t)), np.where(np.diff(t) > 0.25)[0] + 1):
        if len(seg) < 20:
            continue
        # A time window prevents the smoother spanning large holes.
        series = pd.Series(f[seg], index=pd.to_datetime(t[seg], unit="D"))
        trend[seg] = series.rolling(
            pd.Timedelta(days=window), center=True, min_periods=10
        ).median()
    residual = f / trend - 1
    sigma = 1.4826 * np.nanmedian(abs(residual))
    keep = np.isfinite(residual) & (residual <= 10 * max(sigma, np.median(e)))
    if keep.sum() < 100:
        raise ValueError("inadequate coverage")
    return dict(
        t=t[keep],
        norm=f[keep],
        trend=trend[keep],
        y=residual[keep] + 1,
        err=(e / trend)[keep],
        accepted=len(idx),
        raw_n=len(time),
        scale=scale,
    )


def phase(t, p, t0):
    return ((t - t0 + p / 2) % p) / p - 0.5


def depth(out, inside):
    return (out - inside) / out


def bin_view(x, y, bins):
    med = binned_statistic(x, y, statistic="median", bins=bins, range=(-1, 1)).statistic
    mask = np.isfinite(med)
    # Zero is the neutral residual. Channel 2 distinguishes empty bins.
    values = np.where(mask, np.arcsinh((1 - med) / 0.0005), 0)
    return np.stack([values, mask]).astype("float32")


def views(t, y, p, t0, hours, ng=301, nl=61):
    ph = phase(t, p, t0)
    return bin_view(ph * 2, y, ng), bin_view(ph * p * 24 / (2.5 * hours), y, nl)


NAMES = [
    "depth",
    "hours",
    "snr",
    "asymmetry",
    "ingress",
    "egress",
    "scatter",
    "odd_even",
    "secondary",
    "radius_proxy",
]


def features(t, y, p, t0, hours):
    x = phase(t, p, t0) * p * 24 / hours
    out = y[(abs(x) > 1) & (abs(x) < 2.4)]
    base = np.median(out) if len(out) else np.median(y)
    scatter = max(1e-8, 1.4826 * np.median(abs(y[abs(x) > 1] - base)))

    def dip(mask):
        return depth(base, np.median(y[mask])) if mask.any() else np.nan

    inside = abs(x) < 0.5
    d = dip(inside)
    odd = np.rint((t - t0) / p).astype(int) % 2 == 1
    left = dip((x > -0.5) & (x < -0.25))
    right = dip((x > 0.25) & (x < 0.5))
    center = dip(abs(x) <= 0.25)
    sec = dip(abs(x) > p * 12 / hours - 0.5)
    return [
        d,
        hours,
        d * np.sqrt(inside.sum()) / scatter,
        abs(left - right),
        center - left,
        center - right,
        scatter,
        abs(dip(inside & odd) - dip(inside & ~odd)),
        sec,
        np.sqrt(max(0, d)),
    ]


def prepare():
    from .catalog import RAW, DATA, digest
    import hashlib

    cache = DATA / "processed"
    cache.mkdir(exist_ok=True)
    df = pd.read_csv(DATA / "selection.csv")
    log = pd.read_csv(DATA / "source_manifest.csv")
    used = []
    for row in df.itertuples():
        i = log.index[log["product"] == row.product]
        if len(i) != 1 or log.loc[i[0], "status"] != "ok":
            continue
        path = RAW / row.product
        key = hashlib.sha256(
            (
                digest(path)
                + digest(Path(__file__))
                + str((row.period, row.epoch, row.hours))
            ).encode()
        ).hexdigest()
        dest = cache / (row.event + ".npz")
        if not dest.exists() or np.load(dest)["key"] != key:
            try:
                a = clean(*read_fits(path, row.mission))
                t, y = a["t"], a["y"]
                if (
                    abs(phase(t, row.period, row.epoch)) * row.period * 24
                    < row.hours / 2
                ).sum() < 3:
                    raise ValueError("sparse transit")
                args = t, y, row.period, row.epoch, row.hours
                g, l = views(*args)
                np.savez_compressed(dest, **a, g=g, l=l, x=features(*args), key=key)
            except ValueError as exc:
                log.loc[i, "preprocessing"] = str(exc)
                continue
        with np.load(dest) as z:
            log.loc[i, "preprocessing"] = "ready"
            used.append(
                dict(
                    event=row.event,
                    n=len(z["t"]),
                    accepted=int(z["accepted"]),
                    **dict(zip(NAMES, z["x"]))
                )
            )
    log.to_csv(DATA / "source_manifest.csv", index=False)
    result = df.merge(
        pd.DataFrame(used), on="event", validate="one_to_one", suffixes=("", "_feature")
    )
    assert result.groupby(["mission", "host"]).split.nunique().max() == 1
    result.drop(columns="hours_feature").to_csv(
        DATA / "split_manifest.csv", index=False
    )
    print(result.groupby(["split", "label"]).size())
    return result
