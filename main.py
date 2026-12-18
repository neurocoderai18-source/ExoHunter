"""Run from the project root. See README for the frozen sample."""

import argparse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "download",
            "prepare",
            "train",
            "experiments",
            "figures",
            "all",
            "search",
        ],
    )
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--fits")
    p.add_argument("--mission", choices=["Kepler", "TESS"], default="Kepler")
    p.add_argument("--period", type=float, nargs=2, default=[0.6, 12])
    p.add_argument("--durations", nargs="+", type=float, default=[1.2, 2.5, 4, 6, 8])
    p.add_argument("--resolution", type=float, default=5)
    p.add_argument("--minimum", type=int, default=3)
    a = p.parse_args()
    if a.stage == "search":
        if not a.fits:
            p.error("--fits is required for search")
        from src.search import blind_search
        from src.photometry import clean, read_fits
        import pandas as pd

        x = clean(*read_fits(a.fits, a.mission))
        hits, period, power = blind_search(
            x["t"], x["y"], *a.period, a.durations, a.resolution, a.minimum
        )
        pd.DataFrame(dict(period=period, power=power)).to_csv(
            "periodogram.csv", index=False
        )
        print(pd.DataFrame(hits))
    if a.stage in ("download", "all"):
        from src.nasa_data import download

        download(a.limit, frozen=a.frozen)
    if a.stage in ("prepare", "all"):
        from src.photometry import prepare

        prepare()
    if a.stage in ("train", "all"):
        from src.train import run

        run(reuse=a.reuse)
    if a.stage in ("experiments", "all"):
        from src.experiments import analyze

        analyze()
    if a.stage in ("figures", "all"):
        from src.visualize import render

        render()


if __name__ == "__main__":
    main()
