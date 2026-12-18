"""Derived summaries. Keep seed scatter separate from host resampling."""

import pandas as pd
import numpy as np
from .cohort import OUT
from .statistics import host_mean, CUT
from src.train import SEEDS
from .physics import transit


def tables():
    models = pd.read_csv(OUT / "models.csv")
    models[models.seed != "ensemble"].groupby(["role", "model"])[
        ["accuracy", "pr_auc", "f1", "recall"]
    ].agg(["mean", "std"]).to_csv(OUT / "seeds.csv")
    d = pd.read_csv(OUT / "scores.csv")
    blind = pd.read_csv(OUT / "blind.csv")
    meta = pd.read_csv("data/v2/kepler.csv").drop_duplicates("host")
    b = blind.merge(meta[["host", "ppm"]], on="host")
    b["direct"] = b.category == "direct"
    records = []
    for (method, n), group in b.groupby(["method", "quarters"]):
        for name, part in [
            ("confirmed", group[group.label == 1]),
            ("false_positive", group[group.label == 0]),
            ("shallow", group[(group.label == 1) & (group.ppm < 500)]),
        ]:
            records.append(
                dict(
                    method=method,
                    windows=n,
                    sample=name,
                    direct=part.direct.sum(),
                    harmonics=(part.category == "harmonic").sum(),
                    miss=(part.category == "miss").sum(),
                    top5=part.top5.sum(),
                    flagged=part.flag.sum(),
                    recovered=part.recovered.sum(),
                    median_error=part.relative_error.median(),
                    snr=part.snr.median(),
                    **host_mean(part.direct, part.host),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "search_summary.csv", index=False)
    paired = (
        b.query("label==1 and method=='robust'")
        .pivot(index="host", columns="quarters", values="direct")
        .astype(int)
    )
    differences = [
        dict(contrast=f"{n} vs 1", **host_mean(paired[n] - paired[1], paired.index))
        for n in [2, 3]
    ]
    pd.DataFrame(differences).to_csv(OUT / "window_changes.csv", index=False)
    scores = d[d["mode"] == "FP32"].copy()
    scores["retained"] = (
        np.where(scores.positive, scores.score, 1 - scores.score) >= 0.8
    )
    scores["error"] = scores.label != scores.positive
    scores["retained_error"] = scores.error & scores.retained
    real = scores[scores.role != "injection"]
    real.groupby(["role", "label"]).agg(
        n=("event", "size"),
        errors=("error", "sum"),
        retained=("retained", "sum"),
        retained_errors=("retained_error", "sum"),
        noise=("noise_ppm", "median"),
        depth=("depth_ppm", "median"),
        span=("days", "median"),
        points=("points", "median"),
        global_fill=("global_fill", "median"),
        local_fill=("local_fill", "median"),
    ).to_csv(OUT / "shift.csv")
    rows = []
    for (mode, role), group in d[d.role != "calibration"].groupby(["mode", "role"]):
        y = (
            group.label.to_numpy()
            if role != "injection"
            else (group.ppm > 0).astype(int).to_numpy()
        )
        p = group.positive.to_numpy()
        rows.append(
            dict(
                mode=mode,
                role=role,
                n=len(y),
                accuracy=np.mean(y == p),
                recall=p[y == 1].mean(),
                fpr=p[y == 0].mean(),
                agreement=group.agreement.mean(),
                confidence_change=group.confidence_shift.mean(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "decisions.csv", index=False)
    rows = []
    for mode, group in d.query("role=='injection'").groupby("mode"):
        for seed in SEEDS:
            p = group[f"s{seed}"] >= CUT
            rows.append(
                dict(
                    mode=mode,
                    seed=seed,
                    weak=p[group.ppm.between(1, 200)].mean(),
                    strong=p[group.ppm >= 500].mean(),
                    control=p[group.ppm == 0].mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "fixed_cut_seeds.csv", index=False)
    # Save a physical example using one trial's parameters on a fine plotting grid.
    profile = (
        pd.read_csv(OUT / "physical.csv").query("period==4.3 and ppm==500").iloc[0]
    )
    hours = np.linspace(-4, 4, 361)
    series = {"hours": hours}
    for key, exp in [("instant", 1.0e-6), ("integrated", 0.020433)]:
        flux, _ = transit(
            hours / 24, profile.period, 0, profile.radius, profile.impact, exp
        )
        series[key] = (flux - 1) * 1e6
    pd.DataFrame(series).to_csv(OUT / "example.csv", index=False)


if __name__ == "__main__":
    tables()
