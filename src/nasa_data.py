"""Select one event per host and retrieve one MAST product per target."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, UTC
from pathlib import Path
import argparse, json, re, time, threading
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astroquery.mast import Observations
from .catalog import snapshot, digest, DATA, RAW

LIST = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_1_lc.sh"
BASE = "https://mast.stsci.edu/api/v0.1/Download/file/?uri="
LABELS = {"CONFIRMED": 1, "FALSE POSITIVE": 0, "CANDIDATE": -1, "CP": 1, "FP": 0}
LOCK = threading.Lock()


def sector():
    path = RAW / "s1.txt"
    if not path.exists():
        r = requests.get(LIST, timeout=100)
        r.raise_for_status()
        path.write_bytes(r.content)
    return {
        int(i): f
        for f, i in re.findall(
            r" -o (tess\d+-s0001-(\d+)-\d+[-_]s_lc\.fits)", path.read_text()
        )
    }


def parse(df, mission):
    k = mission == "Kepler"
    cols = (
        "kepid kepoi_name koi_disposition koi_period koi_time0bk koi_duration koi_depth koi_srad koi_steff koi_kepmag"
        if k
        else "tid toi tfopwg_disp pl_orbper pl_tranmid pl_trandurh pl_trandep st_rad st_teff st_tmag"
    ).split()
    d = df.rename(
        columns=dict(
            zip(
                cols,
                "host event disposition period epoch hours ppm radius teff mag".split(),
            )
        )
    ).copy()
    d["mission"] = mission
    d["label"] = d.disposition.map(LABELS)
    if not k:
        d["epoch"] -= 2457000
        d["event"] = "TOI-" + d.event.astype(str)
    d = d.dropna(subset=["label", "period", "epoch", "hours", "ra", "dec"]).copy()
    d["label"] = d.label.astype(int)
    return d[
        d.period.between(0.6, 12) & d.hours.between(1, 8) & (d.hours < 4 * d.period)
    ]


def choose(limit):
    snapshot()
    k = parse(pd.read_csv(RAW / "cumulative.csv"), "Kepler")
    t = parse(pd.read_csv(RAW / "toi.csv", dtype={"toi": str}), "TESS")
    files = sector()
    assert files
    t = t[t.host.isin(files) & t.disposition.isin(["CP", "FP"])].copy()
    t["product"] = t.host.map(files)
    k["product"] = k.host.map(lambda i: f"kplr{i:09d}-2009350155506_llc.fits")
    # Choose before class balancing to avoid preferring planets in mixed systems.
    k = k.sort_values("event").sample(frac=1, random_state=713).drop_duplicates("host")
    t = t.sort_values("event").sample(frac=1, random_state=713).drop_duplicates("host")
    sky = lambda d: SkyCoord(d.ra.to_numpy(), d.dec.to_numpy(), unit="deg")
    t["nearest_kic_arcsec"] = sky(t).match_to_catalog_sky(sky(k))[1].arcsec
    t = t[t.nearest_kic_arcsec > 60].copy()
    t["split"] = "external"
    groups = [t]
    for label, n in [(1, limit // 2), (0, limit // 2), (-1, max(2, limit // 25))]:
        part = k[k.label == label].head(n).copy()
        part["split"] = (
            "explore"
            if label == -1
            else np.where(
                np.arange(len(part)) % 20 < 14,
                "train",
                np.where(np.arange(len(part)) % 20 < 17, "val", "test"),
            )
        )
        groups.append(part)
    d = pd.concat(groups, ignore_index=True)
    assert not d.duplicated(["mission", "host"]).any()
    return d


def uri(row):
    i = f"{row.host:09d}"
    if row.mission == "Kepler":
        return f"mast:Kepler/url/missions/kepler/lightcurves/{i[:4]}/{i}/{row.product}"
    return f"mast:TESS/product/{row.product}"


def fetch(row):
    file = RAW / row.product
    part = file.with_suffix(".part")
    log = file.with_suffix(".json")
    if file.exists() and log.exists():
        previous = json.loads(log.read_text())
        if previous.get("sha256") == digest(file):
            return previous
    record = dict(
        archive="MAST",
        mission=row.mission,
        host=row.host,
        product=row.product,
        observation=("Q3" if row.mission == "Kepler" else "S1") + f"-{row.host}",
        url=BASE + uri(row),
        status="failed",
        preprocessing="pending",
    )
    for attempt in range(3):
        try:
            with LOCK:
                time.sleep(0.32)
            status, msg, _ = Observations.download_file(
                uri(row),
                local_path=str(part),
                force_on_prem=True,
                cache=False,
                verbose=False,
            )
            if status != "COMPLETE":
                raise IOError(str(msg))
            with fits.open(part, memmap=False) as hd:
                h = hd[0].header
                k = row.mission == "Kepler"
                assert h["KEPLERID" if k else "TICID"] == row.host
                assert h["QUARTER" if k else "SECTOR"] == (3 if k else 1)
                assert hd[1].data["PDCSAP_FLUX"].size > 0
                record.update(
                    release=h.get("DATA_REL"),
                    version=h.get("PROCVER"),
                    rows=len(hd[1].data),
                )
            part.replace(file)
            record.update(status="ok", sha256=digest(file), bytes=file.stat().st_size)
            break
        except Exception as exc:
            record["error"] = "HTTP 404" if "404" in str(exc) else type(exc).__name__
            if "404" in str(exc):
                break
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
    record["retrieved"] = datetime.now(UTC).isoformat()
    log.write_text(json.dumps(record))
    return record


def download(limit, workers=4, frozen=False):
    DATA.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    path = DATA / "selection.csv"
    if frozen:
        old = pd.read_csv(DATA / "source_manifest.csv")
        wanted = old.query("archive=='MAST' and status=='ok'")["product"]
        d = pd.read_csv(path)
        d = d[d["product"].isin(wanted)]
    else:
        d = choose(limit)
        d.to_csv(path, index=False)
    print(d.groupby(["mission", "split", "label"]).size(), flush=True)
    rows = []
    for table in ["cumulative", "toi"]:
        meta = RAW / (table + ".json")
        if meta.exists():
            rows.append(
                dict(
                    archive="NASA Exoplanet Archive",
                    product=table,
                    status="ok",
                    **json.loads(meta.read_text()),
                )
            )
    if frozen:
        rows = old[old.archive != "MAST"].to_dict("records")
    with ThreadPoolExecutor(workers) as pool:
        for i, record in enumerate(pool.map(fetch, d.itertuples()), 1):
            rows.append(record)
            if i % 10 == 0 or i == len(d):
                print(
                    i, sum(x["status"] == "failed" for x in rows), "failed", flush=True
                )
                frame = pd.DataFrame(rows)
                if not frozen:
                    frame.to_csv(DATA / "source_manifest.csv", index=False)
    if frozen:
        check = (
            old.query("archive=='MAST' and status=='ok'").set_index("product").sha256
        )
        assert check.eq(
            frame.set_index("product").sha256.reindex(check.index)
        ).all(), "Archive changed"
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--frozen", action="store_true")
    args = parser.parse_args()
    download(args.limit, frozen=args.frozen)
