"""Development-only comparison. No V1 test stars enter the pilot."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .search import assess


def worker(row):
    event, label, p = row
    with np.load(f"data/processed/{event}.npz") as z:
        return [
            dict(event=event, label=label, **assess(z["t"], z["y"], m, p))
            for m in ["standard", "robust", "TLS"]
        ]


def pilot():
    d = (
        pd.read_csv("data/split_manifest.csv")
        .query("split=='val'")
        .groupby("label")
        .head(12)
    )
    with ProcessPoolExecutor(2) as pool:
        rows = [
            x
            for result in pool.map(
                worker,
                d[["event", "label", "period"]].itertuples(index=False, name=None),
            )
            for x in result
        ]
    df = pd.DataFrame(rows)
    print(df.groupby(["label", "method"])[["recovered", "top5", "flag"]].mean())
    df.to_csv("results/v2/development.csv", index=False)


if __name__ == "__main__":
    pilot()
