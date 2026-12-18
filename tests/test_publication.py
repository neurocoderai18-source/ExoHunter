"""Reconcile the compact published outputs without downloading mission files."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

R = Path("results")


def test_manifest():
    products = pd.read_csv("data/source_manifest.csv").query("archive=='MAST'")
    used = products.query("preprocessing=='ready'")
    sample = pd.read_csv("data/split_manifest.csv")
    assert set(sample["product"]) == set(used["product"])
    assert used.sha256.str.fullmatch("[a-f0-9]{64}").all()
    assert used.sha256.is_unique
    assert used.status.eq("ok").all()
    assert (sample.n <= sample.accepted).all()


def test_reported_decisions():
    from src.evaluate import metrics

    p = pd.read_csv(R / "predictions.csv")
    m = pd.read_csv(R / "metrics.csv").query("seed=='ensemble'")
    for r in m.itertuples():
        d = p[(p.model == r.model) & (p.split == r.split)]
        values = metrics(d.label.to_numpy(), d.score.to_numpy(), r.threshold)
        for name, value in values.items():
            assert getattr(r, name) == pytest.approx(value, abs=2e-6)


def test_offline_demo():
    from src.train import ensemble, predict
    import torch

    nets = ensemble()
    pred = pd.read_csv(R / "predictions.csv").query("model=='dual'").set_index("event")
    for event in json.loads((R / "demo.json").read_text()):
        with np.load(R / (event + ".npz")) as a:
            g, l = [torch.tensor(a[key][None]) for key in ["g", "l"]]
            assert predict(nets, g, l).mean() == pytest.approx(
                pred.loc[event, "score"], abs=2e-5
            )


def test_paired_control():
    d = pd.read_csv(R / "injections.csv")
    trials = d.groupby(["host", "period", "epoch", "added"])
    assert trials.ppm.nunique().eq(8).all()
    assert trials.ppm.min().eq(0).all()
    assert d[d.ppm == 0].snr.eq(0).all()
