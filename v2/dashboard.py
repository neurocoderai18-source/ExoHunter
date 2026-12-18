"""Interactive V2 simulation. The published benchmark stays fixed under the controls."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .physics import transit, orbit
from .precision import MODES, convert, scores
from src.photometry import clean, views, phase
from .cohort import OUT

CY, VI, AM = "#60e8eb", "#b99cff", "#ffc174"


@st.cache_resource
def variants():
    from src.train import ensemble

    nets = ensemble()
    return {m: convert(nets, m)[0] for m in MODES}


def disk(k, b, x):
    # Radial specific intensity for a quadratic limb-darkening law.
    coord = np.linspace(-1.04, 1.04, 301)
    r2 = coord[:, None] ** 2 + coord[None, :] ** 2
    mu = np.sqrt(np.maximum(0, 1 - r2))
    intensity = np.where(r2 <= 1, 1 - 0.35 * (1 - mu) - 0.25 * (1 - mu) ** 2, np.nan)
    fig = go.Figure(
        go.Heatmap(
            x=coord,
            y=coord,
            z=intensity,
            showscale=False,
            hoverinfo="skip",
            colorscale=[[0, "#aa4b28"], [0.5, "#f39446"], [1, "#ffe5a1"]],
        )
    )
    fig.add_shape(
        type="line",
        x0=-1.3,
        x1=1.3,
        y0=b,
        y1=b,
        line=dict(color="#acaedd", width=1, dash="dot"),
    )
    fig.add_shape(
        type="circle",
        x0=x - k,
        x1=x + k,
        y0=b - k,
        y1=b + k,
        fillcolor="#061022",
        line=dict(width=1, color="white"),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=285,
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False, range=[-1.36, 1.36]),
        yaxis=dict(visible=False, scaleanchor="x", range=[-1.12, 1.12]),
    )
    st.plotly_chart(
        fig,
        theme=None,
        width="stretch",
        config={"displayModeBar": False, "staticPlot": True},
    )


def laboratory(metrics, show):
    import torch

    st.caption(
        "SYNTHETIC   /   Circular orbit, solar stellar density and quadratic limb darkening. Measured Kepler noise with known transits masked."
    )
    controls, chart = st.columns([1, 2.25], gap="large")
    with controls:
        k = st.slider("Radius ratio", 0.005, 0.125, 0.04, 0.001, format="%.3f")
        period = st.slider("Period (days)", 1.5, 10.0, 4.3, 0.1)
        b = st.slider("Impact parameter", 0.0, 0.99, 0.35, 0.01)
        noise = st.slider("Added noise (ppm)", 0, 1000, 100, 25)
        mode = st.selectbox("Numerical precision", MODES)
        location = st.slider("Position along transit", -0.6, 0.6, 0.0, 0.01)
    with np.load("results/background.npz") as bg:
        t, f, e, q = [bg[key] for key in "tfeq"]
        event = str(bg["event"])
    good = np.isfinite(t)
    t, f, e, q = [v[good] for v in (t, f, e, q)]
    t0 = t.min() + 0.7
    profile, h = transit(t, period, t0, k, b)
    observed = f * profile + np.random.default_rng(12).normal(
        size=len(t)
    ) * noise * 1e-6 * np.nanmedian(f)
    a = clean(t, observed, e, q)
    g, l = views(a["t"], a["y"], period, t0, h)
    values = []
    for name, nets in variants().items():
        typ = torch.float16 if name == "FP16" else torch.float32
        p = scores(
            nets, torch.tensor(g[None], dtype=typ), torch.tensor(l[None], dtype=typ)
        ).numpy()
        values.append(dict(precision=name, score=p.mean(), sd=p.std()))
    results = pd.DataFrame(values).set_index("precision")
    selected = results.loc[mode]
    with chart:
        hours = np.linspace(-1.3 * h, 1.3 * h, 501)
        model, _ = transit(hours / 24, period, 0, k, b)
        stellar, summary = st.columns([1.2, 1])
        with stellar:
            axis, _, _ = orbit(period, k, b)
            disk(k, b, axis * np.sin(2 * np.pi * location * h / (24 * period)))
        with summary:
            st.metric("Exposure-averaged depth", f"{(1-model.min())*1e6:,.0f} ppm")
            st.metric("Contact duration", f"{h:.2f} h")
            st.metric(
                f"{mode} score · seed SD", f"{selected.score:.3f} ± {selected.sd:.3f}"
            )
        xx = phase(a["t"], period, t0) * period * 24
        keep = abs(xx) < 1.3 * h
        fig = go.Figure()
        fig.add_scatter(
            x=xx[keep],
            y=(a["y"][keep] - 1) * 1e6,
            mode="markers",
            marker=dict(color=VI, size=4, opacity=0.55),
            name="Simulated photometry",
        )
        fig.add_scatter(
            x=hours,
            y=(model - 1) * 1e6,
            line=dict(color=CY, width=3),
            name="Transit model",
        )
        fig.add_vline(x=location * h, line_color=AM, line_dash="dot")
        show(fig, "Hours from center", "Flux residual (ppm)", 260)
    st.caption(
        f"Background {event}. The controls adjust this example only. Scores describe a catalogue-trained ensemble. INT8 and INT4 use reconstructed FP32 weights. The marker traces a straight chord near conjunction."
    )
    col, summary = st.columns([2, 1], gap="large")
    with col:
        st.subheader("Measured response to weak signals")
        p = pd.read_csv(OUT / "precision.csv")
        p = p[p.group.str.isnumeric()].copy()
        p["ppm"] = p.group.astype(int)
        fig = go.Figure()
        for name, c in zip(MODES, [CY, VI, AM, "#ff8d9b"]):
            d = p[p["mode"] == name].sort_values("ppm")
            fig.add_scatter(
                x=d.ppm.astype(str),
                y=d["mean"],
                mode="lines+markers",
                name=name,
                line=dict(color=c, width=4 if name == mode else 1.5),
            )
        fig.update_xaxes(type="category")
        fig.update_yaxes(range=[0, 1.04])
        show(fig, "Nominal depth (ppm) · 0 is the control", "Positive fraction", 300)
    with summary:
        st.subheader("This simulation")
        st.dataframe(results.round(5), width="stretch")
        st.caption(
            "Scores use the injected ephemeris. The chart aggregates the separate paired experiment on held-out backgrounds."
        )


def comparison(metrics, show):
    st.caption(
        "Frozen V1 ensemble   /   Three observing windows, a separate calibration set and additional TESS sectors"
    )
    df = (
        pd.read_csv(OUT / "models.csv")
        .query("seed=='ensemble' and model=='dual'")
        .set_index("role")
    )
    metrics(
        [
            ("Matched Kepler hosts", int(df.loc["windows_1", "n"])),
            ("New TESS hosts", int(df.loc["new_tess", "n"])),
            ("New TESS accuracy", f"{df.loc['new_tess','accuracy']:.1%}"),
            ("Kepler Q2–4 accuracy", f"{df.loc['windows_3','accuracy']:.1%}"),
        ]
    )
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Blind recovery")
        d = pd.read_csv(OUT / "blind.csv").query("label==1 and method=='robust'")
        ct = pd.crosstab(d.quarters, d.category)
        fig = go.Figure()
        for col, c in zip(["direct", "harmonic", "miss"], [CY, AM, VI]):
            if col in ct:
                fig.add_bar(
                    x=["Q3", "Q3 + Q4", "Q2 – Q4"],
                    y=ct[col],
                    name=col.title(),
                    marker_color=c,
                )
        fig.update_layout(barmode="stack")
        show(fig, "Observations", "Confirmed hosts")
    with b:
        st.subheader("Calibration under transfer")
        cal = pd.read_csv(OUT / "calibration.csv")
        fig = go.Figure()
        for name, c in [("raw", CY), ("scaled", VI)]:
            r = (
                cal[cal.variant == name]
                .set_index("role")
                .loc[["test", "windows_1", "external", "new_tess"]]
            )
            fig.add_bar(
                x=["V1 K", "Fresh K", "V1 TESS", "New TESS"],
                y=r.ece,
                name=name.title(),
                marker_color=c,
            )
        show(fig, "Validation panels", "Expected calibration error")
    st.caption(
        "The 1% period tolerance is unchanged. ECE uses ten bins. The temperature was fitted on separate Kepler hosts."
    )
    st.dataframe(
        cal[["role", "variant", "n", "coverage", "retained_accuracy", "brier", "ece"]]
        .replace({"windows_1": "Q3 only", "windows_2": "Q3 + Q4", "windows_3": "Q2–4"})
        .round(3),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Coverage is the share with assigned-class confidence ≥ 0.80. Test and external refer to the historical V1 panels."
    )
