"""Only times and intensities cross the search boundary."""

from . import CONFIG
import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter
from src.search import compare, blind_search


def mad(y):
    return max(1e-10, 1.4826 * np.median(abs(y - np.median(y))))


def filtered(t, y):
    """Suppress short-term drift and isolated uncorroborated downward spikes."""
    flat = y.copy()
    for group in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.25) + 1):
        flat[group] /= median_filter(y[group], size=61, mode="reflect")
    sigma = mad(flat)
    near = flat < 1 - 2 * sigma
    adjacent = np.diff(t) < 0.032
    supported = np.r_[False, near[:-1] & adjacent] | np.r_[near[1:] & adjacent, False]
    keep = (flat > 1 - 7 * sigma) | supported
    return t[keep], flat[keep]


def ranked(periods, powers):
    inds = []
    for i in np.argsort(-powers):
        if not np.isfinite(powers[i]):
            continue
        if all(abs(periods[i] / periods[j] - 1) >= 0.01 for j in inds):
            inds.append(i)
        if len(inds) == 5:
            break
    return inds


def detect(t, y, method="robust"):
    if method == "standard":
        peaks, _, _ = blind_search(t, y)
        return [float(a["period"]) for a in peaks], (
            float(peaks[0]["strength"]) if peaks else 0.0
        )
    if method == "TLS":
        from transitleastsquares import transitleastsquares

        fit = transitleastsquares(t, y, verbose=False).power(
            period_min=0.6,
            period_max=12,
            n_transits_min=3,
            show_progress_bar=False,
            use_threads=1,
            oversampling_factor=2,
            duration_grid_step=1.2,
            transit_depth_min=2e-5,
        )
        if not np.isfinite(fit.period) or fit.SDE == 0:
            return [], 0.0
        peaks = [float(fit.period)]
        for j in ranked(fit.periods, fit.power):
            if all(abs(fit.periods[j] / p - 1) >= 0.01 for p in peaks):
                peaks.append(float(fit.periods[j]))
        return peaks[:5], float(fit.SDE)
    if method != "robust":
        raise ValueError(method)
    t, y = filtered(t, y)
    # Constant fractional period steps limit endpoint timing drift to ~0.033 d.
    grid = np.geomspace(0.6, 12, 1 + int(np.ceil(np.log(20) * np.ptp(t) / 0.033)))
    model = BoxLeastSquares(t, y, dy=np.full(len(t), mad(y)))
    fit = model.power(
        grid, np.array([1.2, 2, 3, 4.5, 6, 8]) / 24, objective="snr", oversample=5
    )
    peaks = []
    for i in np.argsort(-fit.power):
        p = grid[i]
        if any(abs(p / q - 1) < 0.01 for q in peaks):
            continue
        epoch = fit.transit_time[i]
        mask = model.transit_mask(t, p, fit.duration[i], epoch)
        if len(np.unique(np.rint((t[mask] - epoch) / p))) < 3:
            continue
        if not peaks:
            strength = float(fit.power[i])
        peaks.append(float(p))
        if len(peaks) == 5:
            break
    return peaks, strength if peaks else 0.0


def evaluate_peak(peaks, strength, truth, method):
    period = peaks[0] if peaks else np.nan
    category = compare(period, truth)
    flag = bool(peaks) and strength >= (CONFIG["strength_cut"][method])
    return dict(
        method=method,
        recovered_period=period,
        relative_error=abs(period / truth - 1),
        category=category,
        top5=any(compare(p, truth) == "direct" for p in peaks),
        alternatives="|".join(map(str, peaks)),
        strength=strength,
        flag=flag,
        recovered=flag and category == "direct",
    )


def assess(t, y, method, truth):
    peaks, power = detect(t, y, method)
    return evaluate_peak(peaks, power, truth, method)
