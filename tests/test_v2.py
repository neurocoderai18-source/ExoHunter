"""Small physical and statistical fixtures independent of MAST and CUDA."""

import numpy as np
import pandas as pd
import pytest
import torch
from src.models import TransitNet
from src.photometry import REFERENCE
from v2.cohort import stitch
from v2.physics import transit, orbit
from v2.search import detect, evaluate_peak
from v2.statistics import host_mean, temperature, scaled
from v2.precision import encode, pack, unpack, convert


def test_clock_offsets():
    assert REFERENCE["TESS"] - REFERENCE["Kepler"] == 2167
    bjd = 2457150.38
    assert bjd - REFERENCE["TESS"] == pytest.approx(150.38)


def test_exposure_and_geometry():
    p = 3.0
    t = np.linspace(-0.16, 0.16, 401)
    a, d = transit(t, p, 0, 0.05, 0)
    assert np.allclose(a, a[::-1], atol=1e-8)
    assert a[0] == 1 and 0.0025 < 1 - a.min() < 0.0032
    assert orbit(p, 0.05, 0.8)[2] < d
    instantaneous, _ = transit(t, p, 0, 0.05, 0, 1.0e-6)
    assert np.max(abs(a - instantaneous)) > 0.0001
    with pytest.raises(ValueError):
        orbit(p, 0.05, 1.2)


def test_quarters():
    a = dict(t=np.array([3, 4]), y=np.array([1.0, 0.99]))
    b = dict(t=np.array([8, 9]), y=np.array([1.0, 1.0]))
    t, y = stitch([b, a])
    assert t.tolist() == [3, 4, 8, 9] and y.tolist() == [1, 0.99, 1, 1]
    with pytest.raises(ValueError):
        stitch([a, a])


def test_period_and_null():
    t = np.arange(0, 29, 0.020433)
    y, h = transit(t, 3.45, 0.7, 0.065, 0.2)
    p, s = detect(t, y + np.random.default_rng(71).normal(0, 0.0002, len(t)))
    assert evaluate_peak(p, s, 3.45, "robust")["recovered"]
    assert not evaluate_peak([], 0.0, 3.45, "robust")["recovered"]
    assert evaluate_peak([6.9], 20.0, 3.45, "robust")["category"] == "harmonic"


@pytest.mark.parametrize("bits", [4, 8])
def test_quantized_packing(bits):
    w = torch.tensor([[0.0, 0.0, 0.0], [-0.7, 0.07, 0.2], [3.0, -0.001, -0.4]])
    q, scale = encode(w, bits)
    raw = pack(q, bits)
    assert len(raw) == (5 if bits == 4 else 9)
    decoded = unpack(raw, bits, w.shape)
    assert torch.equal(q, decoded)
    assert torch.all(abs(w - decoded * scale) <= scale / 2 + 1.0e-6)


def test_reconstruction_and_original():
    m = TransitNet().eval()
    g, l = torch.randn(4, 2, 301), torch.randn(4, 2, 61)
    ref = m(g, l)
    n, stats = convert([m], "INT4")
    other, _ = convert([m], "INT4")
    assert torch.equal(n[0](g, l), other[0](g, l))
    assert torch.equal(m(g, l), ref)
    assert 0 < stats["payload_bytes"] < 7713 * 4 and stats["rmse"] > 0


def test_temperature():
    p = np.array([0.01, 0.02, 0.9, 0.99])
    t = temperature(np.array([0, 1, 1, 0]), p)
    assert t > 1
    assert np.allclose(scaled(p, 1), p)
    assert np.array_equal(scaled(p, t) >= scaled(0.45, t), p >= 0.45)


def test_paired_bootstrap():
    result = host_mean([0, 0, 1], [1, 1, 2])
    assert result["hosts"] == 2 and result["mean"] == 0.5
    assert result["lower"] == 0 and result["upper"] == 1
    assert host_mean([0, 0], [1, 2])["upper"] == 0


def test_fresh_hosts():
    v1 = pd.read_csv("data/selection.csv")
    k = pd.read_csv("data/v2/kepler.csv")
    t = pd.read_csv("data/v2/tess.csv")
    assert not set(k.host) & set(v1.host)
    assert not set(t.host) & set(v1.host)
    assert k.groupby("host").role.nunique().max() == 1
    assert (t.nearest_prior_arcsec > 60).all() and (k.nearest_prior_arcsec > 60).all()
    assert t.host.is_unique
    assert t.disposition.isin(["CP", "FP"]).all()
    assert k[k.role == "fresh"].groupby("host").window.nunique().eq(3).all()


def test_frozen_v2_panel():
    from v2 import CONFIG
    from v2.archive import DATES

    d = pd.read_csv("results/v2/kepler_panel.csv")
    fresh = d.query("role=='fresh'")
    assert set(sum(CONFIG["windows"], [])) == set(DATES)
    for n in (1, 2, 3):
        group = fresh[fresh.quarters == n]
        assert set(group.host) == set(fresh.host)
        assert group.windows.eq("+".join(map(str, CONFIG["windows"][n - 1]))).all()
    assert not set(fresh.host) & set(d[d.role == "calibration"].host)


def test_physical_pairs_and_recall():
    scores = pd.read_csv("results/v2/scores.csv").query("role=='injection'")
    assert scores.groupby(["host", "period", "ppm"])["mode"].nunique().eq(4).all()
    assert scores.groupby(["host", "period"]).impact.nunique().eq(1).all()
    d = scores[scores.ppm.between(1, 200)].groupby("mode").positive.mean()
    c = (
        pd.read_csv("results/v2/contrasts.csv")
        .query("contrast=='weak'")
        .set_index("mode")
    )
    assert np.allclose(d - d["FP32"], c.loc[d.index, "mean"])


def test_fp32_checkpoint_replay():
    from src.train import ensemble
    from v2.precision import scores

    key = "K00183.01"
    with np.load(f"results/{key}.npz") as z:
        x, y = torch.tensor(z["g"][None]), torch.tensor(z["l"][None])
    table = pd.read_csv("results/v2/scores.csv")
    for name in ("FP32", "INT8", "INT4"):
        nets, _ = convert(ensemble(), name)
        p = scores(nets, x, y).mean().item()
        expected = table[(table["mode"] == name) & (table.event == key)].score.item()
        assert p == pytest.approx(expected, abs=3e-5)
