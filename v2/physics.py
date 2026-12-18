"""Circular orbit with a solar density prior, quadratic limb darkening and exposure integration."""

from . import CONFIG
import numpy as np
import batman


def orbit(period, radius, impact):
    if period <= 0 or not 0 < radius < 1 or not 0 <= impact < 1 + radius:
        raise ValueError("invalid crossing geometry")
    a = 4.2083 * period ** (2 / 3)
    if a <= 1 + radius:
        raise ValueError("orbit intersects star")
    duration = (
        period
        * 24
        / np.pi
        * np.arcsin(np.sqrt(((1 + radius) ** 2 - impact**2) / (a * a - impact**2)))
    )
    return a, np.degrees(np.arccos(impact / a)), duration


def transit(t, period, epoch, radius, impact, exposure=0.020433):
    a, inc, h = orbit(period, radius, impact)
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc = epoch, period, radius, a, inc
    p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, CONFIG["limb_darkening"], "quadratic"
    model = batman.TransitModel(
        p,
        np.ascontiguousarray(t, dtype=float),
        supersample_factor=CONFIG["subsamples"],
        exp_time=exposure,
        nthreads=1,
    )
    return model.light_curve(p), h
