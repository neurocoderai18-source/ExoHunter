"""ExoHunter. Local Streamlit instrument with a self-contained demonstration."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.photometry import phase, views, clean, read_fits
from src.search import blind_search

st.set_page_config(page_title="ExoHunter", page_icon="✧", layout="wide")
st.markdown(
    """<style>
header[data-testid=stHeader]{background:transparent}
.block-container {padding-top:3.2rem;max-width:1460px}
[data-testid=stSidebar]{background:linear-gradient(160deg,#101f38,#080f20 76%);border-right:1px solid #203451}
[data-testid=stMetricValue]{font-weight:520;font-size:1.85rem;letter-spacing:-1px}
[data-testid=stMetricLabel] p{color:#a9bad6}
h1,h2,h3{letter-spacing:-.035em}
.eyebrow{font:600 12px monospace;color:#65e6ec;letter-spacing:2px;margin-bottom:8px}
.brand{font-size:30px;letter-spacing:-1.4px;font-weight:680;margin:0 0 0.2rem}
</style>""",
    unsafe_allow_html=True,
)
CY = "#5ce1e6"
VI = "#b69cff"
AM = "#ffb875"
R = Path("results")


@st.cache_data
def table(path, stamp):
    return pd.read_csv(path)


def load(name):
    path = Path(name)
    return table(path, path.stat().st_mtime_ns)


def result(name):
    return load(R / (name + ".csv"))


def show(fig, x, y, h=315):
    fig.update_layout(
        template="plotly_dark",
        height=h,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=15, t=15, b=5),
        font=dict(color="#b9cce5"),
        xaxis_title=x,
        yaxis_title=y,
        hovermode="closest",
        legend=dict(orientation="h", y=1.15),
    )
    fig.update_xaxes(gridcolor="#1a3049", zeroline=False)
    fig.update_yaxes(gridcolor="#1a3049", zeroline=False)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


def scatter(x, y, xlab, ylab, color=CY, line=False, h=315):
    fig = go.Figure(
        go.Scattergl(
            x=x,
            y=y,
            mode="lines" if line else "markers",
            marker=dict(size=3, color=color),
            line=dict(color=color, width=1.7),
        )
    )
    show(fig, xlab, ylab, h)


def metrics(items):
    for c, (k, v) in zip(st.columns(len(items)), items):
        c.metric(k, v)


def plot_view(v, local=False, attrib=None, h=290):
    x = ((np.arange(v.shape[1]) + 0.5) / v.shape[1] - 0.5) * (5 if local else 1)
    y = np.where(v[1] > 0, -500 * np.sinh(v[0]), np.nan)
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="markers+lines",
            marker=dict(size=4),
            line=dict(color=VI if local else CY),
        )
    )
    if attrib is not None:
        fig.add_bar(
            x=x,
            y=attrib,
            name="Score change",
            marker_color=AM,
            opacity=0.45,
            yaxis="y2",
        )
        fig.update_layout(
            yaxis2=dict(
                overlaying="y", side="right", showgrid=False, title="Score change"
            ),
            showlegend=False,
        )
    show(
        fig,
        "Offset in transit durations" if local else "Orbital phase",
        "Residual (ppm)",
        h,
    )


def chart(m, cols):
    fig = go.Figure()
    for c, color in zip(cols, [CY, VI, AM]):
        fig.add_bar(
            x=m.model.str.title(),
            y=m[c],
            name={"pr_auc": "PR area", "balanced": "Balanced accuracy"}.get(
                c, c.title()
            ),
            marker_color=color,
        )
    fig.update_yaxes(range=[0, 1.03])
    show(fig, "", "Score", 310)


@st.cache_resource
def networks():
    from src.train import ensemble

    return ensemble()


@st.cache_data
def periodogram(t, y, lo, hi):
    return blind_search(t, y, lo, hi)


if not (R / "demo.json").exists():
    st.info(
        "Run the experiment stages first or open a clean copy with the published demo."
    )
    st.stop()
df = load("data/split_manifest.csv").set_index("event")
demo = json.loads((R / "demo.json").read_text())
m = result("metrics").query("seed=='ensemble'")
km = m.query("split=='test'")
tm = m.query("split=='external'")
model = km.query("model=='dual'").iloc[0]
pages = [
    "Mission Overview",
    "Stellar Explorer",
    "Transit Detection",
    "AI Classification",
    "Weak Signal Laboratory",
    "Cross-Mission Evaluation",
    "Model Comparison",
    "Scientific Findings",
    "Precision Lab",
    "Validation Study",
]
with st.sidebar:
    st.markdown(
        '<div class="brand"><span style="color:#5ce1e6">✧</span> ExoHunter</div>',
        unsafe_allow_html=True,
    )
    st.caption("Transit photometry  /  Research edition")
    st.divider()
    page = st.radio("Workspace", pages[8:] + pages[:8], label_visibility="collapsed")
    st.divider()
    if page in pages[8:]:
        st.caption("V2   /   Numerical precision and independent validation")
        st.caption(
            "Synthetic controls and new cohorts are separate from the original V1 dashboard below."
        )
        if Path("docs/research_v2.pdf").exists():
            st.download_button(
                "Download V2 report",
                Path("docs/research_v2.pdf").read_bytes(),
                "ExoHunter-V2.pdf",
            )
    else:
        st.caption("V1   /   Historical study")
    local = Path("data/processed")
    offline = True if page in pages[8:] else st.toggle("Precomputed demo", value=True)
    available = (
        demo if offline else [e for e in df.index if (local / (e + ".npz")).exists()]
    )
    if not available:
        st.caption("No full cache present. Using demonstration targets.")
        available = demo
    ev = (
        demo[1]
        if page in pages[8:]
        else st.selectbox(
            "Observation",
            available,
            index=available.index(demo[1]) if demo[1] in available else 0,
        )
    )
    row = df.loc[ev]
    if page not in pages[8:]:
        st.caption(f"{row.mission}  ·  {row.split}  ·  {row.disposition}")
    st.caption(
        "Independent student project using public NASA data. No NASA affiliation."
    )
path = R / (ev + ".npz") if ev in demo else local / (ev + ".npz")
with np.load(path) as file:
    z = dict(file)
t, y = z["t"], z["y"]
timeunit = "BKJD" if row.mission == "Kepler" else "BTJD"
host = ("KIC " if row.mission == "Kepler" else "TIC ") + str(row.host)


def over(s):
    st.markdown(f'<div class="eyebrow">{s}</div>', unsafe_allow_html=True)


over(
    "EXOHUNTER    /    "
    + (
        "KEPLER  +  TESS"
        if page in (pages[0], *pages[5:])
        else (
            f"{row.mission.upper()}   /   {host}"
            if page != pages[4]
            else "SYNTHETIC INJECTIONS"
        )
    )
)
st.title(page)
if page == pages[8]:
    from v2.dashboard import laboratory

    laboratory(metrics, show)
elif page == pages[9]:
    from v2.dashboard import comparison

    comparison(metrics, show)
elif page == pages[0]:
    metrics(
        [
            ("Unique stars", f"{len(df):,}"),
            ("Processed curves", f"{len(df):,}"),
            ("Labelled events", f"{sum(df.label>=0):,}"),
            ("Dual CNN · Kepler PR area", f"{model.pr_auc:.3f}"),
        ]
    )
    st.divider()
    left, right = st.columns([1.9, 1])
    with left:
        st.subheader("A closer look at transit")
        st.caption(
            f"{ev}   ·   {host}   ·   {row.period:.5f} days   ·   catalogue fold"
        )
        plot_view(z["l"], True, h=270)
    with right:
        st.subheader("Archive labels")
        st.caption("One signal per retained host")
        counts = df.label.value_counts().reindex([1, 0, -1], fill_value=0)
        fig = go.Figure(
            go.Pie(
                values=counts,
                labels=["Confirmed", "False positive", "Candidate"],
                hole=0.76,
                sort=False,
                marker=dict(colors=[CY, VI, AM]),
                textinfo="none",
            )
        )
        fig.update_layout(
            height=260,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c1d4ec"),
            margin=dict(l=0, r=0, t=5, b=5),
            legend=dict(orientation="h", y=-0.04),
            annotations=[dict(text=f"{len(df):,}", showarrow=False, font_size=25)],
        )
        st.plotly_chart(fig, theme=None, width="stretch")
    st.subheader("Kepler test performance")
    forest = km[km.model == "forest"].iloc[0]
    st.caption(
        f"On {int(model.n)} held-out stars, the dual CNN and forest achieved similar precision–recall areas of {model.pr_auc:.3f} and {forest.pr_auc:.3f}."
    )
    chart(km, ["balanced", "pr_auc"])
elif page == pages[1]:
    product = row["product"]
    source = load("data/source_manifest.csv").set_index("product").loc[product]
    st.markdown(
        f"[MAST observation]({source.url})  ·  {ev}  ·  {product}  ·  release {int(source.release)}"
    )
    st.caption(f"SHA-256  {source.sha256}")
    metrics(
        [
            ("Target", host),
            ("Temperature", f"{row.teff:,.0f} K"),
            ("Radius", f"{row.radius:.2f} R☉"),
            ("Coverage", f"{np.ptp(t):.1f} d"),
        ]
    )
    if "time" in z:
        raw, flux = z["time"], z["flux"]
    else:
        raw, flux, *_ = read_fits("data/raw/" + row["product"], row.mission)
    st.subheader("Calibrated aperture flux")
    scatter(raw, flux, timeunit, "Electrons / second")
    st.subheader("Quality-filtered photometry")
    st.caption(
        f"{int(row.accepted):,} accepted cadences from {len(raw):,} rows. {len(t):,} points after processing."
    )
    scatter(t, z["norm"], timeunit, "Normalized flux", VI)
    scatter(t, y, timeunit, "Detrended flux")
elif page == pages[2]:
    st.caption(
        "Blind search uses only time and flux. Catalogue values enter the comparison after peak selection."
    )
    lo, hi = st.slider("Search range in days", 0.5, 20.0, (0.6, 12.0), 0.1)
    if hi <= lo:
        st.stop()
    if "power" in z and (lo, hi) == (0.6, 12.0):
        x, power = z["period"], z["power"]
        peaks = result("search").query("event==@ev").to_dict("records")
    else:
        peaks, x, power = periodogram(t, y, lo, hi)
    if not peaks:
        st.warning("Fewer than three observable transits.")
        st.stop()
    peak = peaks[0]
    metrics(
        [
            ("BLS peak", f"{peak['period']:.5f} d"),
            ("Catalogue", f"{row.period:.5f} d"),
            ("Box duration", f"{peak['hours']:.2f} h"),
            ("Catalogue-fold depth", f"{row.depth*1e6:,.0f} ppm"),
        ]
    )
    scatter(x, power, "Trial period (days)", "Box depth S/N", line=True)
    fold = st.radio("Fold on", ["Blind peak", "Catalogue"], horizontal=True)
    p, e, d = (
        (peak["period"], peak["epoch"], peak["hours"])
        if fold == "Blind peak"
        else (row.period, row.epoch, row.hours)
    )
    g, l = views(t, y, p, e, d)
    col1, col2 = st.columns(2)
    with col1:
        plot_view(g)
    with col2:
        plot_view(l, True)
    st.dataframe(
        pd.DataFrame(peaks)[["period", "epoch", "hours", "strength", "observed"]],
        hide_index=True,
    )
elif page == pages[3]:
    pred = result("predictions").query("model=='dual' and event==@ev").iloc[0]
    decision = (
        "Insufficient evidence"
        if pred.abstain
        else ("Planet-like transit" if pred.prediction else "Likely false positive")
    )
    st.subheader(decision)
    st.caption(
        f"{ev}  ·  {row.split} partition  ·  archive disposition {row.disposition}. Scores describe model behavior and cannot confirm planets."
    )
    metrics(
        [
            ("Dual score", f"{pred.score:.3f}"),
            ("Confidence", f"{pred.confidence:.3f}"),
            ("Entropy", f"{pred.entropy:.3f} bits"),
            ("Seed SD", f"{pred.disagreement:.3f}"),
        ]
    )
    import torch
    from src.experiments import occlusion

    st.subheader("Occlusion sensitivity")
    st.caption(
        "Amber bars show the change in score when that window is replaced by the continuum. Positive values mean masking reduced the score."
    )
    a, b = occlusion(networks(), *[torch.tensor(z[k][None]) for k in ["g", "l"]])
    plot_view(z["g"], False, a[0])
    plot_view(z["l"], True, b[0])
elif page == pages[4]:
    import torch
    from src.experiments import inject
    from src.train import predict

    with np.load(R / "background.npz") as bg:
        t, f, e, q = (bg[k] for k in "tfeq")
        st.caption(
            f"Synthetic dip on {bg['event']} with known windows masked. Set depth to zero for the control."
        )
    c1, c2, c3 = st.columns(3)
    ppm = c1.slider("Depth (ppm)", 0, 5000, 500, 25)
    per = c2.slider("Period (days)", 1.5, 10.0, 4.3, 0.1)
    dur = c3.slider("Duration (hours)", 1.0, 6.0, 3.0, 0.25)
    t0 = np.nanmin(t) + 0.7
    a = clean(t, inject(t, f, per, t0, dur, ppm), e, q)
    g, l = views(a["t"], a["y"], per, t0, dur)
    score = predict(networks(), torch.tensor(g[None]), torch.tensor(l[None])).mean()
    metrics(
        [
            ("Synthetic score", f"{score:.3f}"),
            ("Validation threshold", f"{model.threshold:.2f}"),
        ]
    )
    plot_view(l, True)
    st.caption(
        "Measured response across all simulated trials. A positive at zero depth is a false alarm."
    )
    d = result("injections").groupby("ppm").positive.mean()
    scatter(d.index, d, "Depth (ppm)", "Positive fraction", line=True)
elif page == pages[5]:
    a = tm.query("model=='dual'").iloc[0]
    metrics(
        [
            ("Kepler balanced accuracy", f"{model.balanced:.3f}"),
            ("TESS balanced accuracy", f"{a.balanced:.3f}"),
            ("Change", f"{a.balanced-model.balanced:+.3f}"),
        ]
    )
    st.write(
        f"Frozen Kepler models scored {int(a.n)} independent TESS hosts. Different baselines, noise and follow-up selection all affect this comparison."
    )
    fig = go.Figure()
    for label, d, c in [("Kepler", km, CY), ("TESS", tm, VI)]:
        fig.add_bar(x=d.model, y=d.balanced, name=label, marker_color=c)
    show(fig, "", "Balanced accuracy")
    st.dataframe(
        tm[["model", "accuracy", "precision", "recall", "f1", "pr_auc", "ece"]].round(
            3
        ),
        hide_index=True,
    )
elif page == pages[6]:
    st.caption(
        "Five seeds per method. The operating point maximizes balanced accuracy on validation stars."
    )
    chart(km, ["precision", "recall", "pr_auc"])
    st.dataframe(km.round(4), hide_index=True)
    st.image("figures/11_confusion.png")
else:
    b = result("search").query("rank==1 and label==1")
    inj = result("injections")
    st.subheader("Can we recover the period without the catalogue?")
    st.write(
        f"The top peak matched {sum(b.result=='direct')} of {len(b)} confirmed Kepler periods within 1%. Another {sum(b.result=='harmonic')} matched a tested harmonic."
    )
    st.subheader("What happens when no transit is added?")
    st.write(
        f"The classifier called {inj[inj.ppm==0].positive.mean():.1%} of controls planet-like. Its response to a folded curve cannot establish a detection."
    )
    st.subheader("What limits the inference?")
    st.write(
        "One quarter or sector, short periods, selected labels and sparse bins limit generalization. Calibration and attribution describe this sample only."
    )
    st.markdown(
        "[Archive labels](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html) · [MAST](https://archive.stsci.edu/) · [Shallue & Vanderburg (2018)](https://doi.org/10.3847/1538-3881/aa9e09)"
    )
    if Path("docs/research_report.pdf").exists():
        st.download_button(
            "Read the report",
            Path("docs/research_report.pdf").read_bytes(),
            "research_report.pdf",
        )
