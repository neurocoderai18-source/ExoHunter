"""Evaluation, calibration and paired resampling at the host level."""

from . import CONFIG
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import precision_recall_curve, auc
from src.evaluate import metrics
from .cohort import OUT

CUT = CONFIG["decision_cut"]
REPS = CONFIG["bootstrap_reps"]


def scaled(p, temperature):
    return expit(logit(np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)) / temperature)


def temperature(y, p):
    z = logit(np.clip(p, 1e-7, 1 - 1e-7))

    def nll(t):
        return np.mean(np.logaddexp(0, z / t) - y * z / t)

    return minimize_scalar(nll, method="bounded", bounds=(0.1, 10)).x


def interval(draws):
    return dict(zip(["lower", "upper"], np.percentile(draws, [2.5, 97.5])))


def host_mean(values, hosts):
    """Equal host weighting. Preserve matched observations within each block."""
    means = (
        pd.Series(np.asarray(values, dtype=float))
        .groupby(np.asarray(hosts))
        .mean()
        .to_numpy()
    )
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    samples = rng.choice(means, (REPS, len(means))).mean(1)
    return dict(hosts=len(means), mean=means.mean(), **interval(samples))


def area(y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    return auc(rec, prec)


def paired(y, dual, forest):
    # Input must contain exactly one row per host.
    rng = np.random.default_rng(CONFIG["paired_model_seed"])
    draws = []

    def values(i):
        truth = y[i]
        dp, fp = dual[i], forest[i]
        acc = np.mean((dp >= CUT) == truth)
        da = area(truth, dp)
        return [acc, da, acc - np.mean((fp >= 0.64) == truth), da - area(truth, fp)]

    for _ in range(REPS):
        index = rng.integers(0, len(y), len(y))
        if len(np.unique(y[index])) == 2:
            draws.append(values(index))
    return [
        dict(metric=name, estimate=estimate, n=len(y), **interval(col))
        for name, estimate, col in zip(
            ["dual_accuracy", "dual_pr", "delta_accuracy", "delta_pr"],
            values(np.arange(len(y))),
            np.array(draws).T,
        )
    ]


def reliability(df):
    fit = df[df.role == "calibration"]
    temp = temperature(fit.label.to_numpy(), fit.score.to_numpy())
    rows, bins, risk = [], [], []
    for role, d in df[df.role != "calibration"].groupby("role"):
        y = d.label.to_numpy()
        p = d.score.to_numpy()
        pred = p >= CUT
        for name, T in [("raw", 1.0), ("scaled", temp)]:
            q = scaled(p, T)
            conf = np.maximum(q, 1 - q)
            entropy = -q * np.log2(q) - (1 - q) * np.log2(1 - q)
            # Preserve decisions. Change confidence ranking only.
            cut = scaled(CUT, T)
            ok = np.where(pred, q, 1 - q) >= 0.8
            rows.append(
                dict(
                    role=role,
                    variant=name,
                    temperature=T,
                    retained=ok.sum(),
                    coverage=ok.mean(),
                    retained_accuracy=(
                        np.mean(pred[ok] == y[ok]) if ok.any() else np.nan
                    ),
                    **metrics(y, q, cut)
                )
            )
            for i in range(10):
                mask = np.minimum((q * 10).astype(int), 9) == i
                if mask.any():
                    bins.append(
                        dict(
                            role=role,
                            variant=name,
                            bin=i,
                            count=mask.sum(),
                            score=q[mask].mean(),
                            observed=y[mask].mean(),
                        )
                    )
            for key, u in [
                ("1-max", 1 - conf),
                ("entropy", entropy),
                ("disagreement", d.sd.to_numpy()),
            ]:
                order = np.argsort(u, kind="stable")
                wrong = np.cumsum(pred[order] != y[order])
                for n, e in enumerate(wrong, 1):
                    risk.append(
                        dict(
                            role=role,
                            variant=name,
                            criterion=key,
                            n=n,
                            coverage=n / len(y),
                            risk=e / n,
                            accuracy=1 - e / n,
                        )
                    )
    for name, data in [("reliability", bins), ("calibration", rows), ("risk", risk)]:
        pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False)
