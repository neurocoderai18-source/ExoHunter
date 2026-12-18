import numpy as np
import pandas as pd
import torch
import pytest
from src.evaluate import uncertainty, metrics, threshold, bootstrap
from src.models import TransitNet, restore
from src.experiments import occlusion
from src.photometry import NAMES


@pytest.mark.parametrize("mode", ["global", "local", "dual"])
def test_checkpoint(mode, tmp_path):
    torch.manual_seed(31)
    net = TransitNet(mode).eval()
    g, l = torch.randn(3, 2, 301), torch.randn(3, 2, 61)
    out = net(g, l)
    assert out.shape == (3,)
    file = tmp_path / "weights.pt"
    torch.save(net.state_dict(), file)
    assert torch.equal(out, restore(file, mode)(g, l))
    if mode == "dual":
        a, b = occlusion([net], g, l)
        assert a.shape == (3, 301) and b.shape == (3, 61)


def test_metrics():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.8, 0.7, 0.6])
    m = metrics(y, p, 0.5)
    assert m["accuracy"] == 0.75 and m["tp"] == 2 and m["fp"] == 1
    assert m["f1"] == pytest.approx(0.8)
    assert 0.6 < threshold(y, p) <= 0.7
    ci = bootstrap(y, p, 0.5, np.array([1, 2, 2, 3]), 50)
    assert ci.shape == (2, 2)


def test_entropy():
    u = uncertainty(np.array([[0.2, 0.99], [0.8, 0.99]]), 0.5)
    assert np.allclose(u["disagreement"], [0.3, 0])
    assert np.isclose(u["entropy"][0], 1)
    assert list(u["abstain"]) == [True, False]


def test_partitions():
    d = pd.read_csv("data/split_manifest.csv")
    assert d.groupby(["mission", "host"]).split.nunique().max() == 1
    assert d.event.is_unique
    assert set(d.query("split=='train'").label) == {0, 1}
    assert (d.query("label==-1").split == "explore").all()
    assert (d.query("mission=='TESS'").nearest_kic_arcsec > 60).all()
    assert not set(NAMES) & {
        "event",
        "host",
        "disposition",
        "label",
        "ppm",
        "kepler_name",
        "split",
    }
