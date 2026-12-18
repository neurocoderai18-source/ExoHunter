"""Publication figures. Read frozen measurements, never train here."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from .evaluate import calibration
from .photometry import phase

OUT = Path("results")
FIG = Path("figures")
BG = "#081326"
INK = "#eff6ff"
CY = "#51e0e0"
VI = "#b298ff"
AM = "#ffb875"
MUT = "#a3bad4"
COLORS = [CY, VI, AM, "#81c6ff", "#ff879c", "#c4ed95"]
NAMES = {
    "forest": "Forest",
    "logistic": "Logistic",
    "mlp": "MLP",
    "global": "Global",
    "local": "Local",
    "dual": "Dual",
}


def page(i, title, sub, n=1, rows=1, height=5.6):
    fig, axes = plt.subplots(rows, n, figsize=(11, height), squeeze=False)
    fig.subplots_adjust(
        left=0.105, right=0.96, bottom=0.16, top=0.76, wspace=0.35, hspace=0.6
    )
    fig.text(0.065, 0.91, title, fontsize=20, weight="bold")
    fig.text(0.066, 0.84, sub, color=MUT, fontsize=11)
    fig.text(
        0.066,
        0.035,
        f"EXOHUNTER     /     {i:02d}",
        fontsize=9,
        color=CY,
        weight="bold",
    )
    fig.text(
        0.96,
        0.035,
        "KEPLER    +    TESS      /      STUDENT RESEARCH",
        fontsize=8,
        ha="right",
        color=MUT,
    )
    return axes.ravel()


def save(name):
    for ext in ["png", "pdf"]:
        plt.savefig(FIG / (name + "." + ext), dpi=210)
    plt.close()


def decoded(v):
    return np.where(v[1] > 0, -500 * np.sinh(v[0]), np.nan)


def steps(ax, v, span, caption, color=CY):
    x = ((np.arange(v.shape[1]) + 0.5) / v.shape[1] - 0.5) * span
    ax.plot(x, decoded(v), ".-", ms=4, lw=1.1, color=color)
    ax.set(xlabel=caption, ylabel="Residual (ppm)")
    return x


def render():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": "#385271",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUT,
            "ytick.color": MUT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#1c304b",
            "legend.frameon": False,
            "axes.prop_cycle": matplotlib.cycler(color=COLORS),
            "pdf.fonttype": 42,
        }
    )
    read = lambda name: pd.read_csv(OUT / (name + ".csv"))
    df = pd.read_csv("data/split_manifest.csv")
    pred = read("predictions").query("split=='test'")
    met = read("metrics").query("seed=='ensemble'")
    test = met.query("split=='test'").set_index("model")
    dual = pred.query("model=='dual'")
    ev = json.loads((OUT / "demo.json").read_text())[1]
    row = df.set_index("event").loc[ev]
    z = np.load(OUT / (ev + ".npz"))
    t, y = z["t"], z["y"]
    ph = phase(t, row.period, row.epoch)
    tag = f"{ev}    /    KIC {row.host}    /    Kepler Q3"
    (a,) = page(
        1,
        "One event per host",
        f"{len(df):,} archived time series retained after quality and coverage checks",
    )
    counts = (
        pd.crosstab(df.split, df.label)
        .reindex(["train", "val", "test", "external", "explore"])
        .fillna(0)
    )
    counts.rename(
        columns={1: "Confirmed", 0: "False positive", -1: "Unresolved"}
    ).plot.bar(ax=a, rot=0, color=[AM, VI, CY])
    a.set(xlabel="", ylabel="Stars")
    save("01_sample")
    (a,) = page(
        2,
        "Brightness through one quarter",
        tag + "    /    calibrated aperture photometry",
    )
    a.scatter(z["time"], z["flux"], s=3)
    a.set(xlabel="Time (BKJD)", ylabel="PDCSAP flux (electrons / s)")
    save("02_light_curve")
    a, b = page(
        3,
        "Removing the slow trend",
        tag + "    /    a two-day sliding median follows the local continuum",
        2,
    )
    a.scatter(t, z["norm"], s=2, label="Cleaned")
    a.plot(t, z["trend"], color=AM, lw=1, label="Trend")
    a.legend()
    a.set(xlabel="Time (BKJD)", ylabel="Normalized flux")
    b.scatter(t, y, s=2, color=VI)
    b.set(xlabel="Time (BKJD)", ylabel="Detrended flux")
    save("03_cleaning")
    a, b = page(
        4,
        "How much light is missing?",
        tag + f"    /    median depth estimate {row.depth*1e6:,.0f} ppm",
        2,
    )
    for ax, flux, label in [
        (a, z["norm"], "Before detrending"),
        (b, y, "After detrending"),
    ]:
        mask = abs(ph * row.period * 24) < row.hours * 1.7
        ax.scatter(ph[mask] * row.period * 24, flux[mask], s=4, alpha=0.5)
        ax.axvspan(-row.hours / 2, row.hours / 2, color=VI, alpha=0.15)
        ax.set(xlabel="Hours from transit center", ylabel="Relative flux", title=label)
    b.axhline(1 - row.depth, color=AM, ls="--")
    save("04_depth")
    peak = read("search").query("event==@ev and rank==1").iloc[0]
    (a,) = page(
        5,
        "Blind box search",
        tag
        + f"    /    strongest period {peak.period:.5f} d, catalogue {row.period:.5f} d",
    )
    a.plot(z["period"], z["power"], lw=0.8)
    a.axvline(peak.period, color=AM, ls="--")
    a.set(xlabel="Trial period (days)", ylabel="Box depth S/N")
    save("05_periodogram")
    (a,) = page(
        6,
        "Repeated dips line up in phase",
        tag + f"    /    catalogue fold at {row.period:.6f} days",
    )
    a.scatter(ph, (y - 1) * 1e6, s=5, alpha=0.45)
    a.set(xlabel="Orbital phase (cycles)", ylabel="Residual (ppm)")
    save("06_fold")
    a, b = page(
        7,
        "An orbit and a close look at transit",
        tag + "    /    gaps indicate empty bins",
        2,
    )
    steps(a, z["g"], 1, "Orbital phase (cycles)")
    steps(b, z["l"], 5, "Time offset / duration", VI)
    save("07_views")
    (a,) = page(
        8,
        "Two views feed a single logit",
        "Illustrative architecture    /    tensor shapes omit the batch dimension",
    )
    a.axis("off")
    for x, title, lines, color in [
        (0.01, "Global", ["2 × 301", "8 × 150", "16 × 75", "16 × 6"], CY),
        (0.22, "Local", ["2 × 61", "8 × 30", "16 × 15", "16 × 6"], VI),
        (
            0.43,
            "Branch operation",
            [
                "Signal and mask",
                "Conv 5, ReLU, max pool",
                "Conv 5, ReLU, max pool",
                "Conv 3, ReLU, mean pool",
            ],
            INK,
        ),
        (
            0.79,
            "Joint head",
            ["96 + 96 features", "192 → 24, ReLU", "Dropout 30%", "24 → 1 logit"],
            AM,
        ),
    ]:
        a.text(x, 0.9, title, color=color, size=14, weight="bold")
        for j, line in enumerate(lines):
            a.text(x, 0.71 - j * 0.19, line, fontsize=12)
    save("08_architecture")
    (a,) = page(
        9,
        "Learning curves across random starts",
        "Dual CNN    /    thin lines show individual seeds, stopping uses validation loss",
    )
    for i, (_, s) in enumerate(read("history").query("mode=='dual'").groupby("seed")):
        for col, c in [("train", CY), ("val", VI)]:
            a.plot(s.epoch, s[col], c=c, alpha=0.7, label=col if i == 0 else None)
    a.legend()
    a.set(xlabel="Epoch", ylabel="Weighted binary cross-entropy")
    save("09_learning")
    (a,) = page(
        10,
        "Candidate vetting on held-out Kepler hosts",
        f"{len(dual)} events    /    ensemble scores, validation-selected thresholds",
    )
    test.rename(index=NAMES)[["accuracy", "f1", "pr_auc"]].rename(
        columns={"accuracy": "Accuracy", "f1": "F1", "pr_auc": "PR area"}
    ).plot.bar(ax=a, rot=0, width=0.75)
    a.set(ylim=(0, 1.16), xlabel="", ylabel="Score")
    a.legend(ncol=3, loc="upper center")
    save("10_models")
    axes = page(
        11,
        "Which decisions were wrong?",
        "Rows show the archive class and columns show the prediction. P means confirmed or planet-like.",
        3,
        2,
        7,
    )
    for ax, (model, r) in zip(axes, test.iterrows()):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["FP", "P"],
            yticklabels=["FP", "P"],
            title=NAMES[model],
        )
        ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                int(v),
                color=BG if v < cm.max() * 0.55 else INK,
                ha="center",
                va="center",
            )
    save("11_confusion")
    for i, title, xlab, ylab in [
        (
            12,
            "Receiver operating characteristics",
            "False positive rate",
            "True positive rate",
        ),
        (13, "Precision at different recall levels", "Recall", "Precision"),
    ]:
        (a,) = page(
            i, title, "Held-out Kepler    /    confirmed events form the positive class"
        )
        for model, d in pred.groupby("model"):
            if i == 12:
                x, yy, _ = roc_curve(d.label, d.score)
            else:
                yy, x, _ = precision_recall_curve(d.label, d.score)
            a.plot(x, yy, label=NAMES[model])
        a.set(xlabel=xlab, ylabel=ylab, xlim=(0, 1.02), ylim=(0, 1.03))
        a.legend(ncol=2, loc="lower left" if i == 13 else "lower right")
        save(f"{i}_curve")
    inj = read("injections")
    (a,) = page(
        14,
        "Response to injected signals",
        "Synthetic transits on held-out Kepler backgrounds    /    proxy S/N ignores correlated noise",
    )
    pos = inj[inj.ppm > 0]
    bins = pos.groupby(pd.qcut(pos.snr, 10, duplicates="drop"), observed=True)
    a.semilogx(bins.snr.median(), bins.positive.mean(), "o-")
    a.set(
        xlabel="Median injected S/N per decile",
        ylabel="Fraction called planet-like",
        ylim=(-0.02, 1.02),
    )
    save("14_strength")
    (a,) = page(
        15,
        "Can the network separate dips from noise?",
        f"Synthetic transits on {inj.host.nunique()} hosts    /    zero depth is the matched control",
    )
    for added, d in inj.groupby("added"):
        s = d.groupby("ppm").positive.mean()
        a.plot(np.arange(len(s)), s, "o-", label=f"{added} ppm added noise")
    a.set(
        xticks=np.arange(len(s)),
        xticklabels=s.index,
        xlabel="Injected depth (ppm, categorical)",
        ylabel="Positive fraction",
        ylim=(-0.03, 1.05),
    )
    a.legend()
    save("15_depth")
    (a,) = page(
        16,
        "Does the Kepler model transfer?",
        f"Same weights and thresholds    /    {len(dual)} Kepler Q3 and {sum(df.split=='external')} TESS Sector 1 hosts",
    )
    table = met.pivot(index="model", columns="split", values="balanced").rename(
        index=NAMES, columns={"test": "Kepler", "external": "TESS"}
    )
    table.plot.bar(ax=a, rot=0, width=0.68)
    a.axhline(0.5, ls="--", color=MUT)
    a.set(ylim=(0, 1.12), xlabel="", ylabel="Balanced accuracy")
    a.legend(ncol=2, loc="upper center")
    save("16_transfer")
    risk = read("risk")
    for i in [17, 18]:
        (a,) = page(
            i,
            (
                "How reliable are the scores?"
                if i == 17
                else "Errors among retained predictions"
            ),
            (
                "Dual CNN    /    equal-width probability bins"
                if i == 17
                else "Dual CNN    /    retain the most confident decisions first"
            ),
        )
        for split, d in risk.groupby("split"):
            label = "Kepler" if split == "test" else "TESS"
            if i == 17:
                x, v, n = zip(*calibration(d.label.to_numpy(), d.score.to_numpy()))
                a.plot(x, v, "o-", label=label)
                a.set(
                    xlabel="Mean score",
                    ylabel="Observed confirmed fraction",
                    ylim=(-0.02, 1.02),
                )
            else:
                a.plot(d.coverage, d.risk, label=label)
                a.set(xlabel="Fraction retained", ylabel="Error rate", ylim=(0, 1))
        if i == 17:
            a.plot([0, 1], [0, 1], ls="--", color=MUT)
        a.legend()
        save(f"{i}_reliability")
    a, b = page(
        19,
        "Where does masking change the score?",
        tag + "    /    color shows original score minus masked score",
        2,
    )
    oc = np.load(OUT / "occlusion.npz")
    j = list(oc["events"]).index(ev)
    vmax = max(1e-6, abs(oc["g"][j]).max(), abs(oc["l"][j]).max())
    for ax, key, width, label in [
        (a, "g", 1, "Orbital phase"),
        (b, "l", 5, "Offset / duration"),
    ]:
        steps(ax, z[key], width, label)
        ax.axvline(0, ls=":", color=AM)
        im = ax.imshow(
            oc[key][j : j + 1],
            extent=(-width / 2, width / 2, *ax.get_ylim()),
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
            cmap="coolwarm",
            alpha=0.55,
        )
    plt.colorbar(im, ax=[a, b], pad=0.03, fraction=0.03)
    save("19_occlusion")
    wrong = dual[dual.prediction != dual.label].nlargest(2, "confidence")
    if len(wrong):
        axes = page(
            20,
            "Confident errors",
            "Kepler test    /    local views centered using catalogue ephemerides",
            len(wrong),
        )
        for ax, r in zip(axes, wrong.itertuples()):
            data = np.load(f"data/processed/{r.event}.npz")
            steps(ax, data["l"], 5, "Offset / duration")
            ax.set_title(
                f"{r.event}    {int(r.label)} → {r.prediction}    score {r.score:.2f}",
                size=11,
            )
        save("20_errors")
    if (OUT / "compression.csv").exists():
        axes = page(
            21,
            "Half precision on the GPU",
            "Five dual networks    /    time is median device latency for one full Kepler test batch",
            3,
        )
        c = read("compression")
        for ax, col, lab in zip(
            axes,
            ["bytes", "ms", "weak_recall"],
            ["Weight bytes", "Batch time (ms)", "Weak recall"],
        ):
            bars = ax.bar(["FP32", "FP16"], c[col], color=[CY, VI])
            ax.set(ylabel=lab, ylim=(0, max(0.01, c[col].max() * 1.25)))
            ax.bar_label(bars, fmt="%.4g", padding=4)
        save("21_precision")
    (a,) = page(
        22,
        "How well do two views classify known events?",
        f"Kepler test    /    {len(dual)} stars    /    {len(df)} total study hosts across two missions",
    )
    scores = test.loc[
        ["forest", "global", "local", "dual"], ["balanced", "recall", "pr_auc"]
    ]
    scores.rename(
        index=NAMES,
        columns={
            "balanced": "Balanced accuracy",
            "recall": "Recall",
            "pr_auc": "PR area",
        },
    ).plot.barh(ax=a, width=0.75)
    a.set(xlim=(0, 1.08), ylabel="", xlabel="Score")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3)
    save("22_summary")
