"""Snapshot the NASA Exoplanet Archive with explicit column lists."""

import csv, hashlib, json, datetime as dt, urllib.request, urllib.parse
from pathlib import Path

DATA = Path("data")
RAW = DATA / "raw"
TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
FIELDS = {
    "cumulative": (
        "kepid,kepoi_name,kepler_name,koi_disposition,ra,dec,koi_kepmag",
        "koi_period koi_time0bk koi_duration koi_depth koi_srad koi_steff",
        "_err",
    ),
    "toi": (
        "tid,toi,tfopwg_disp,ra,dec,st_tmag,sectors",
        "pl_orbper pl_tranmid pl_trandurh pl_trandep st_rad st_teff",
        "err",
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot():
    RAW.mkdir(parents=True, exist_ok=True)
    for table, (base, params, err) in FIELDS.items():
        path = RAW / (table + ".csv")
        if path.exists():
            continue
        cols = base.split(",") + [
            x + s for x in params.split() for s in ("", err + "1", err + "2")
        ]
        url = (
            TAP
            + "?"
            + urllib.parse.urlencode(
                dict(query=f"select {','.join(cols)} from {table}", format="csv")
            )
        )
        raw = urllib.request.urlopen(url, timeout=120).read()
        assert next(csv.reader(raw.decode().splitlines())) == cols, raw[:300]
        path.write_bytes(raw)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    url=url,
                    sha256=digest(path),
                    retrieved=dt.datetime.now(dt.UTC).isoformat(),
                )
            )
        )
        print(table, len(raw))


if __name__ == "__main__":
    snapshot()
