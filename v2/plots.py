"""Draw follow-up figures solely from saved measurements."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .cohort import OUT

DIR = Path("figures/v2")
CY, VI, GOLD, PINK = "#66e8e2", "#b99bff", "#ffc073", "#ff91aa"
BG, TEXT, MUT = "#071425", "#f1f7ff", "#abc0dd"
PANELS = ["test", "windows_1", "windows_2", "windows_3", "external", "new_tess"]
NAMES = ["Kepler V1", "Q3", "Q3 + Q4", "Q2–4", "TESS S1", "TESS S2–9"]


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def page(i, title, sub, n=1):
    f, axes = plt.subplots(1, n, figsize=(11, 5.7), squeeze=False)
    f.subplots_adjust(left=0.13, right=0.95, bottom=0.18, top=0.74, wspace=0.35)
    f.text(0.07, 0.89, title, fontsize=20, weight="bold")
    f.text(0.071, 0.81, sub, color=MUT, fontsize=11)
    f.text(
        0.07,
        0.04,
        f"EXOHUNTER   /   V2      •      {i:02}",
        fontsize=9,
        color=CY,
        weight="bold",
    )
    f.text(
        0.95, 0.04, "INDEPENDENT STUDENT RESEARCH", fontsize=8, color=MUT, ha="right"
    )
    return axes[0]


def save(name):
    for ext in ("png", "pdf"):
        plt.savefig(DIR / f"{name}.{ext}", dpi=210)
    plt.close()


def render():
    DIR.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": MUT,
            "axes.edgecolor": "#3c536d",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUT,
            "ytick.color": MUT,
            "axes.grid": True,
            "grid.color": "#1c304b",
            "axes.axisbelow": True,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "axes.prop_cycle": matplotlib.cycler(color=[CY, VI, GOLD, PINK]),
        }
    )
    search = read("search_summary")
    models = (
        read("models").query("model=='dual' and seed=='ensemble'").set_index("role")
    )
    a, b = page(
        1,
        "Does a longer baseline help?",
        "Matched hosts   /   filtered BLS on 25 confirmed events, frozen CNN on all 49 stars",
        2,
    )
    s = search.query("method=='robust' and sample=='confirmed'")
    a.errorbar(
        range(3),
        s["mean"],
        yerr=[s["mean"] - s.lower, s.upper - s["mean"]],
        capsize=6,
        marker="o",
    )
    b.plot(
        range(3),
        models.loc[["windows_1", "windows_2", "windows_3"], "accuracy"],
        "o-",
        color=VI,
    )
    for ax, title in [
        (a, "Direct recovery with 95% host intervals"),
        (b, "Known-ephemeris accuracy"),
    ]:
        ax.set(
            xticks=range(3),
            xticklabels=NAMES[1:4],
            xlim=(-0.25, 2.25),
            ylim=(0, 1),
            title=title,
        )
    save("01_windows")
    (a,) = page(
        2,
        "Why did the strongest period miss?",
        "Original Kepler test   /   overlapping flags among 45 non-direct recoveries, including one harmonic",
    )
    d = read("failures").query("result!='direct'")
    flags = d[
        ["few_cycles", "gaps", "near_boundary", "in_top5", "variable", "low_snr"]
    ].sum()
    labels = [
        "< 3 cycles",
        "Gaps",
        "Range edge",
        "In top five",
        "Strong trend",
        "Low S/N",
    ]
    a.bar_label(a.barh(labels, flags, color=[VI] * 5 + [CY]), padding=5)
    a.set(xlim=(0, len(d)), xlabel="Flagged hosts   •   descriptive evidence only")
    save("02_diagnostics")
    (a,) = page(
        3,
        "Three methods on the same Kepler quarter",
        "25 confirmed hosts   /   period tolerance ±1%, before any strength screen",
    )
    s = (
        search.query("windows==1 and sample=='confirmed'")
        .set_index("method")
        .loc[["standard", "robust", "TLS"]]
    )
    for i, col in enumerate(["direct", "top5", "recovered"]):
        a.bar_label(
            a.bar(
                np.arange(3) + 0.22 * (i - 1),
                s[col],
                0.2,
                label=["First peak", "Any of five", "First peak + screen"][i],
            ),
            padding=3,
        )
    a.set(
        xticks=range(3),
        xticklabels=["Standard BLS", "Filtered BLS", "TLS"],
        ylim=(0, 25),
        ylabel="Matched periods",
    )
    a.legend(ncol=3, loc="upper center")
    save("03_methods")
    (a,) = page(
        4,
        "An exposure smooths the transit edges",
        "Synthetic 500 ppm area ratio   /   4.3-day circular orbit, quadratic limb darkening",
    )
    ex = read("example")
    a.plot(ex.hours, ex.instant, label="Instantaneous")
    a.plot(ex.hours, ex.integrated, label="29.4 min exposure", lw=2.4)
    a.set(xlabel="Hours from center", ylabel="Relative flux (ppm)")
    a.legend(loc="lower left")
    save("04_integration")
    (a,) = page(
        5,
        "Blind recovery and known-period response",
        "Synthetic signals   /   90 trials per depth on 30 backgrounds, host bootstrap 95% intervals",
    )
    rec = read("recovery").query("axis=='ppm' and level>0")
    for j, (method, d) in enumerate(rec.groupby("method")):
        a.errorbar(
            np.arange(len(d)) + 0.08 * (2 * j - 1),
            d["mean"],
            yerr=[
                np.maximum(0, d["mean"] - d.lower),
                np.maximum(0, d.upper - d["mean"]),
            ],
            label=(
                "Filtered BLS + period match"
                if method == "blind"
                else "Dual CNN with timing"
            ),
            marker="o",
            capsize=5,
        )
    a.set(
        xticks=range(6),
        xticklabels=d.level.astype(int),
        ylim=(-0.04, 1.06),
        ylabel="Fraction recovered",
        xlabel="Nominal depth (ppm, categorical)",
    )
    a.legend(loc="lower right")
    save("05_recovery")
    p = read("precision")
    modes = [m for m in ("FP32", "FP16", "INT8", "INT4") if m in set(p["mode"])]
    matrix = p.pivot(index="mode", columns="group", values="mean").loc[modes]
    (a,) = page(
        6,
        "Which signals survive precision reduction?",
        "Known-period positive rate (%)   /   zero depth is the control, integer weights reconstructed in FP32",
    )
    levels = ["0", "50", "100", "200", "500", "1000", "2000"]
    data = matrix[levels].to_numpy() * 100
    a.grid(False)
    a.imshow(data, cmap="viridis", aspect="auto", vmin=0, vmax=100)
    for (i, j), value in np.ndenumerate(data):
        a.text(
            j,
            i,
            f"{value:.1f}",
            color=BG if value > 57 else TEXT,
            ha="center",
            va="center",
            weight="bold",
            fontsize=13,
        )
    a.set(
        xticks=range(7),
        xticklabels=levels,
        yticks=range(len(modes)),
        yticklabels=modes,
        xlabel="Nominal depth (ppm)",
    )
    save("06_precision")
    a, b = page(
        7,
        "Weight storage and sensitivity",
        "Payload includes scales and biases   /   paired change in weak minus strong recall relative to FP32",
        2,
    )
    size = read("runtime").set_index("mode").loc[modes]
    a.bar(modes, size.payload_bytes / 1000, color=[CY, CY, VI, VI])
    a.set(ylabel="Parameter payload (kB)")
    c = (
        read("contrasts")
        .query("contrast=='weak_minus_strong'")
        .set_index("mode")
        .loc[modes[1:]]
        * 100
    )
    b.axhline(0, color=MUT, ls="--")
    b.errorbar(
        c.index,
        c["mean"],
        yerr=[c["mean"] - c.lower, c.upper - c["mean"]],
        fmt="o",
        color=GOLD,
        capsize=6,
    )
    b.set(ylabel="Difference (percentage points)", ylim=(-6, 1), xlim=(-0.4, 2.4))
    save("07_payload")
    cal = read("reliability")
    axes = page(
        8,
        "Does Kepler calibration transfer?",
        "Mean score versus empirical confirmed fraction   /   marker size reflects occupied bin count",
        2,
    )
    for ax, role, title in zip(
        axes,
        ["test", "new_tess"],
        ["Kepler V1   ·   155 stars", "TESS S2–9   ·   149 stars"],
    ):
        ax.plot([0, 1], [0, 1], ls="--", c=MUT)
        for (v, d), color in zip(cal[cal.role == role].groupby("variant"), [CY, VI]):
            ax.plot(d.score, d.observed, c=color, lw=1)
            ax.scatter(d.score, d.observed, s=8 + 2 * d["count"], color=color, label=v)
        ax.set(
            xlabel="Mean score",
            ylabel="Observed fraction",
            title=title,
            xlim=(-0.03, 1.03),
            ylim=(-0.05, 1.06),
        )
        ax.legend(loc="upper left")
    save("08_reliability")
    (a,) = page(
        9,
        "Dual CNN minus random forest",
        "Trapezoidal PR area   /   2,000 paired host bootstrap draws within each panel",
    )
    s = read("paired").query("metric=='delta_pr'").set_index("role").loc[PANELS]
    a.axvline(0, ls="--", color=VI)
    a.errorbar(
        s.estimate,
        range(6),
        xerr=[s.estimate - s.lower, s.upper - s.estimate],
        fmt="o",
        capsize=5,
    )
    a.set(
        yticks=range(6),
        yticklabels=NAMES,
        xlabel="PR area difference with 95% intervals",
        ylim=(-0.5, 5.5),
    )
    a.invert_yaxis()
    save("09_paired")
    axes = page(
        10,
        "Which decisions should the model defer?",
        "Raw ensemble ranking   /   entropy and maximum probability induce the same order",
        2,
    )
    risk = read("risk").query("variant=='raw'")
    for ax, metric in zip(axes, ["risk", "accuracy"]):
        for role, color in [("test", CY), ("new_tess", VI)]:
            for criterion, style in [("1-max", "-"), ("disagreement", "--")]:
                d = risk[(risk.role == role) & (risk.criterion == criterion)]
                ax.plot(
                    d.coverage,
                    d[metric],
                    style,
                    color=color,
                    label=("Kepler" if role == "test" else "TESS") + " · " + criterion,
                )
        ax.set(
            xlabel="Fraction retained",
            ylabel="Error rate" if metric == "risk" else "Retained accuracy",
            ylim=(-0.04, 1.04),
        )
    axes[0].legend(loc="upper right", fontsize=9)
    save("10_coverage")
    a, b = page(
        11,
        "More observations improve period recovery",
        "Direct period match at left   /   known-phase recall on weak and strong synthetic signals at right",
        2,
    )
    d = search.query("method=='robust' and sample=='confirmed'")
    a.bar_label(a.bar(NAMES[1:4], d.direct, color=CY), padding=3)
    a.set(ylabel="Direct matches out of 25", ylim=(0, 25))
    for i, col in enumerate(["weak", "strong"]):
        b.bar(
            np.arange(len(modes)) + 0.18 * (2 * i - 1),
            matrix[col],
            0.34,
            label=col.title(),
        )
    b.set(xticks=range(len(modes)), xticklabels=modes, ylabel="Recall", ylim=(0, 1.23))
    b.legend(loc="upper center", ncol=2)
    save("11_findings")


if __name__ == "__main__":
    render()
