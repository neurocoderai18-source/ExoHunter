"""Replay from a prepared V1 checkout. Never replace the historical measurements."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"


def main():
    import argparse, subprocess, sys

    p = argparse.ArgumentParser()
    stages = {
        "archive": ["v2.archive"],
        "audit": ["v2.cohort", "audit"],
        "kepler": ["v2.cohort", "Kepler"],
        "tess": ["v2.cohort", "TESS"],
        "development": ["v2.pilot"],
        "trials": ["v2.trials"],
        "evaluate": ["v2.evaluate"],
        "summaries": ["v2.summaries"],
        "plots": ["v2.plots"],
    }
    p.add_argument("stage", choices=["all", *stages])
    stage = p.parse_args().stage
    for name, cmd in stages.items():
        if stage in ("all", name):
            subprocess.run([sys.executable, "-m", *cmd], check=True)


if __name__ == "__main__":
    main()
