"""No catalogue values enter blind_search."""

import numpy as np
from astropy.timeseries import BoxLeastSquares


def blind_search(
    t, y, lo=0.6, hi=12, durations=(1.2, 2.5, 4, 6, 8), resolution=5, min_transits=3
):
    noise = max(1e-10, 1.4826 * np.median(abs(y - np.median(y))))
    engine = BoxLeastSquares(t, y, dy=np.full(len(t), noise))
    widths = np.array(durations) / 24
    if widths.max() >= lo:
        raise ValueError("trial width must be shorter than minimum period")
    r = engine.autopower(
        widths,
        minimum_period=lo,
        maximum_period=hi,
        frequency_factor=resolution,
        objective="snr",
        oversample=5,
    )
    peaks = []
    for i in np.argsort(-r.power):
        p, epoch, d = r.period[i], r.transit_time[i], r.duration[i]
        if any(abs(p / a["period"] - 1) < 0.01 for a in peaks):
            continue
        seen = engine.transit_mask(t, p, d, epoch)
        count = len(np.unique(np.rint((t[seen] - epoch) / p)))
        if count < min_transits:
            continue
        peaks.append(
            dict(
                period=p, epoch=epoch, hours=24 * d, strength=r.power[i], observed=count
            )
        )
        if len(peaks) == 5:
            break
    return peaks, r.period, r.power


def compare(p, truth, tol=0.01):
    ratio = p / truth
    if abs(ratio - 1) <= tol:
        return "direct"
    if any(abs(ratio / h - 1) <= tol for h in [0.333333333, 0.5, 2, 3]):
        return "harmonic"
    return "miss"
