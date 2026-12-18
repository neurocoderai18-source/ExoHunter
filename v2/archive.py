"""Select new physical hosts and cache verified MAST products separately from V1."""

import json, re, time, threading
from datetime import UTC, datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from . import CONFIG
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from src.catalog import RAW, digest
from src.nasa_data import parse, uri, BASE, LIST

DATA = Path("data/v2")
CACHE = RAW / "v2"
OUT = Path("results/v2")
DATES = {2: "2009259160929", 3: "2009350155506", 4: "2010078095331"}
gate = threading.Lock()


def sky(df):
    return SkyCoord(df.ra.to_numpy(), df.dec.to_numpy(), unit="deg")


def independent(d, previous):
    d = d.copy()
    d["nearest_prior_arcsec"] = sky(d).match_to_catalog_sky(sky(previous))[1].arcsec
    d = d[d.nearest_prior_arcsec > 60].copy()
    if len(d) > 1:
        close = sky(d).match_to_catalog_sky(sky(d), nthneighbor=2)[1].arcsec
        d = d[close > 60]
    return d


def select_k():
    old = pd.read_csv("data/selection.csv")
    d = parse(pd.read_csv(RAW / "cumulative.csv"), "Kepler")
    d = (
        d[(d.label >= 0) & ~d.host.isin(old.host)]
        .sort_values("event")
        .sample(frac=1, random_state=CONFIG["selection_seed"])
        .drop_duplicates("host")
    )
    d = independent(d, old).groupby("label").head(60).copy()
    d["role"] = (
        d.groupby("label")
        .cumcount()
        .map(lambda i: "calibration" if i < 24 else "fresh")
    )
    parts = []
    for q, date in DATES.items():
        a = d if q == 3 else d[d.role == "fresh"]
        parts.append(
            a.assign(
                window=q, product=a.host.map(lambda i: f"kplr{i:09d}-{date}_llc.fits")
            )
        )
    return pd.concat(parts, ignore_index=True).sort_values(["role", "host", "window"])


def sector_index(n):
    url = LIST.replace("sector_1_", f"sector_{n}_")
    file = CACHE / f"sector{n}.txt"
    if not file.exists():
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=65)
                r.raise_for_status()
                assert "mast:TESS/product/" in r.text
                file.write_bytes(r.content)
                break
            except (requests.RequestException, AssertionError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    products = {
        int(i): f
        for f, i in re.findall(
            r" -o (tess\d+-s%04d-(\d+)-\d+[-_]s_lc\.fits)" % n, file.read_text()
        )
    }
    assert len(products) > 500
    return products, dict(
        sector=n,
        url=url,
        sha256=digest(file),
        retrieved=datetime.fromtimestamp(file.stat().st_mtime, UTC).isoformat(),
    )


def select_t():
    prior = pd.concat(
        [
            pd.read_csv("data/selection.csv"),
            pd.read_csv(DATA / "kepler.csv").drop_duplicates("host"),
        ]
    )
    d = parse(pd.read_csv(RAW / "toi.csv", dtype={"toi": str}), "TESS")
    d = (
        d[d.disposition.isin(["CP", "FP"]) & ~d.host.isin(prior.host)]
        .sort_values("event")
        .sample(frac=1, random_state=CONFIG["selection_seed"])
        .drop_duplicates("host")
    )
    d = independent(d, prior)
    products, windows, logs = {}, {}, []
    for n in CONFIG["sectors"]:
        ids, record = sector_index(n)
        logs.append(record)
        for host in d.host:
            if host in ids and host not in products:
                products[host] = ids[host]
                windows[host] = n
        print(n, len(products), flush=True)
        if len(products) >= 155:
            break
    pd.DataFrame(logs).to_csv(DATA / "indices.csv", index=False)
    a = d[d.host.isin(products)].head(155).copy()
    return a.assign(
        window=a.host.map(windows), product=a.host.map(products), role="new_tess"
    )


def retrieve(row):
    path = CACHE / row.product
    log = path.with_suffix(".json")
    part = path.with_suffix(".part")
    if path.exists() and log.exists():
        saved = json.loads(log.read_text())
        if saved.get("sha256") == digest(path):
            return saved
    url = BASE + uri(row)
    k = row.mission == "Kepler"
    record = dict(
        product=row.product,
        host=row.host,
        mission=row.mission,
        window=row.window,
        url=url,
        archive="MAST",
        status="failed",
    )
    for i in range(3):
        try:
            with gate:
                time.sleep(0.4)
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            part.write_bytes(r.content)
            with fits.open(part, memmap=False) as f:
                h = f[0].header
                assert h["KEPLERID" if k else "TICID"] == row.host
                assert h["QUARTER" if k else "SECTOR"] == row.window
                assert f[1].header["BJDREFI"] == (2454833 if k else 2457000)
                assert len(f[1].data["PDCSAP_FLUX"]) > 0
                record.update(
                    rows=len(f[1].data), release=h["DATA_REL"], version=h.get("PROCVER")
                )
            part.replace(path)
            record.update(status="ok", bytes=path.stat().st_size, sha256=digest(path))
            break
        except Exception as exc:
            record["error"] = "404" if "404" in str(exc) else type(exc).__name__
            if record["error"] == "404":
                break
            time.sleep(2 ** (1 + i))
    record["retrieved"] = datetime.now(UTC).isoformat()
    log.write_text(json.dumps(record))
    return record


def download(fresh=False):
    for directory in (CACHE, DATA, OUT):
        directory.mkdir(parents=True, exist_ok=True)
    for name, select in [("kepler", select_k), ("tess", select_t)]:
        path = DATA / (name + ".csv")
        manifest = DATA / (name + "_products.csv")
        if fresh:
            select().to_csv(path, index=False)
        d = pd.read_csv(path)
        if not fresh:
            old = pd.read_csv(manifest).query("status=='ok'").set_index("product")
            d = d[d["product"].isin(old.index)]
        print(name, len(d), d.groupby(["role", "label"]).host.nunique(), flush=True)
        rows = []
        with ThreadPoolExecutor(4) as pool:
            for i, r in enumerate(pool.map(retrieve, d.itertuples()), 1):
                rows.append(r)
                if not fresh:
                    assert r.get("sha256") == old.loc[r["product"], "sha256"]
                if i % 10 == 0 or i == len(d):
                    if fresh:
                        pd.DataFrame(rows).to_csv(manifest, index=False)
                    print(
                        i, sum(x["status"] != "ok" for x in rows), "failed", flush=True
                    )


if __name__ == "__main__":
    import sys

    download("--select" in sys.argv)
