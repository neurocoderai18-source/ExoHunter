import pandas as pd
import numpy as np
import pytest
from astropy.io import fits
from src.nasa_data import parse
from src.photometry import read_fits, clean, depth, phase, views, features
from src.search import blind_search, compare
from src.experiments import inject


def test_catalogue_label_and_bjd():
    df = pd.DataFrame(
        dict(
            tid=[4, 8],
            toi=["1.01", "2.01"],
            tfopwg_disp=["CP", "PC"],
            pl_orbper=3.0,
            pl_tranmid=2457123.5,
            pl_trandurh=2.0,
            ra=1,
            dec=1,
        )
    )
    out = parse(df, "TESS")
    assert list(out.label) == [1] and out.epoch.item() == 123.5


def test_koi_disposition():
    df = pd.DataFrame(
        dict(
            kepid=[4],
            kepoi_name=["K00001.01"],
            koi_disposition=["CONFIRMED"],
            koi_pdisposition=["CANDIDATE"],
            koi_period=3.0,
            koi_time0bk=123.5,
            koi_duration=2.0,
            ra=1,
            dec=1,
        )
    )
    assert parse(df, "Kepler").label.item() == 1


@pytest.mark.parametrize(
    "mission,ref,flag",
    [("Kepler", 2454833, "SAP_QUALITY"), ("TESS", 2457000, "QUALITY")],
)
def test_fits(tmp_path, mission, ref, flag):
    file = tmp_path / "mock.fits"
    h = fits.BinTableHDU.from_columns(
        [
            fits.Column(name=n, array=np.arange(12), format="D")
            for n in ["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", flag]
        ]
    )
    h.header["BJDREFI"] = ref
    h.header["TIMESYS"] = "TDB"
    h.writeto(file)
    assert np.array_equal(read_fits(file, mission)[3], np.arange(12))
    with pytest.raises(ValueError):
        read_fits(file, "TESS" if mission == "Kepler" else "Kepler")


def test_clean():
    t = np.arange(500) * 0.02
    t[10] = t[9]
    f = np.full(500, 20.0)
    f[:3] = [np.nan, np.inf, -1]
    q = np.zeros(500)
    q[5] = 2
    a = clean(t, f, np.ones(500), q)
    assert len(a["t"]) == 495 and np.allclose(a["norm"], 1)
    assert np.all(np.diff(a["t"]) > 0)
    assert np.array_equal(a["y"], clean(t, f, np.ones(500), q)["y"])


def test_gaps():
    t = np.r_[np.arange(200) * 0.02, 6 + np.arange(200) * 0.02]
    y = np.where(t < 5, 10.0, 20.0)
    a = clean(t, y, np.ones_like(t), np.zeros_like(t))
    assert np.allclose(a["y"], 1)


def test_geometry():
    assert depth(100, 99) == pytest.approx(0.01)
    assert np.allclose(phase(np.array([0.0, 1.0, 2.0, 3.0]), 2, 1), [-0.5, 0, -0.5, 0])
    assert compare(1, 2) == "harmonic" and compare(2.1, 2) == "miss"


def test_injection_and_preservation():
    t = np.arange(0, 40, 0.01)
    f = 100 * (1 + 0.002 * np.sin(t / 4))
    y = inject(t, f, 4, 2, 4, 3000)
    assert np.array_equal(inject(t, f, 4, 2, 4, 0), f)
    assert y.min() < f.min()
    a = clean(t, y, np.full_like(t, 0.01), np.zeros_like(t))
    d = features(a["t"], a["y"], 4, 2, 4)[0]
    assert abs(d - 0.003) < 0.00035
    before = ((1 - y / f) > 0.0015).sum()
    after = ((1 - a["y"]) > 0.0015).sum()
    assert abs(before - after) <= 0.1 * before


def test_blind_search():
    t = np.arange(0, 24, 0.02)
    y = inject(t, np.ones_like(t), 2.65, 1.1, 3, 6000) + np.random.default_rng(
        2
    ).normal(0, 0.0002, len(t))
    peaks, _, _ = blind_search(t, y, 0.8, 6, [2, 3], 2)
    assert compare(peaks[0]["period"], 2.65) == "direct"


def test_missing_bins():
    t = np.arange(20) * 0.02
    g, l = views(t, np.ones_like(t), 4, 0, 2)
    assert g.shape == (2, 301) and l.shape == (2, 61)
    assert 0 < g[1].sum() <= len(t) and np.all(g[0] == 0)
