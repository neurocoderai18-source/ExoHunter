# Reproducing the measurements

Use Python 3.12 and a clean environment from the repository root. The tested Windows versions are listed in requirements-tested.txt. CUDA 12.8 is optional for the main study. The FP16 timing experiment requires a CUDA device. These commands are PowerShell.

~~~powershell
git clone https://github.com/neurocoderai18-source/ExoHunter.git
Set-Location ExoHunter
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pytest -q
& $py -m streamlit run app.py
~~~

For a CPU machine replace cu128 with cpu. The Streamlit demo reads the included arrays without any MAST requests. Interrupt the local server before continuing in that terminal.

## Exact cohort

~~~powershell
& $py main.py download --frozen
& $py main.py prepare
& $py main.py train --reuse
& $py main.py experiments
& $py main.py figures
~~~

Equivalently run **main.py all --frozen --reuse**. Frozen download uses the published selection and verifies all previously successful products against their hashes. A changed archive product is an error. data/masks.csv supplies ephemerides for the injection control subset. Live queries are unnecessary for the frozen cohort. Per-event caches store derived series, representations and features. Delete only your own stale derived cache when changing search settings. The search cache assumes the published search parameters. Model reuse is for trusted local checkpoints with matching model code and input fingerprint. Never load arbitrary joblib files.

## Pilot and fresh selection

The active manifests, results and figures are run outputs. Use a separate clone to keep the published run intact while experimenting.

~~~powershell
& $py main.py all --limit 40
& $py main.py download --limit 1200
& $py main.py prepare
& $py main.py train
& $py main.py experiments
& $py main.py figures
~~~

The limit counts requested labelled Kepler hosts, rounded down to an even count. It excludes extra unresolved targets and the fixed independent TESS panel. A pilot's tiny validation and test partitions make it a software check only. A current TAP snapshot can differ from the publication. The downloader reuses existing raw snapshots. Start with an empty raw directory for a new snapshot. Interrupted downloads resume at product boundaries by rerunning the same command. At most four workers share a 0.32 s minimum start spacing. Failures remain in the manifest. Verify downloaded counts before training. Incomplete or single-class evaluation partitions are unsuitable for the published metrics.

## Single blind search

~~~powershell
$inputFile = (Get-ChildItem data/raw/kplr*_llc.fits | Select-Object -First 1).FullName
& $py main.py search --fits $inputFile --mission Kepler --period 0.6 12 --durations 1.2 2.5 4 6 8 --resolution 5 --minimum 3
~~~

This writes periodogram.csv and prints ranked candidates. The resolution is Astropy's frequency factor. A smaller value gives finer spacing. Use a light-curve FITS file with matching mission headers. Never feed the expected period into a search described as blind.

## Data dictionary

* **selection.csv** contains sampled catalogue rows, nominal class, planned partition and product name. Epoch is BKJD for Kepler and BTJD for TESS. Period and epoch errors are in days. Hours and depth use hours and ppm. Radius and temperature use solar units and kelvin. The magnitude is Kepler band or TESS band. Blank fields may be unavailable or mission-specific.
* **source_manifest.csv** records the catalogue URLs and all attempted products. Original FITS headers specify release, processing version and cadence. Observation keys combine observing window and target. A failed request is not evidence of a constant star.
* **split_manifest.csv** keeps processed events, their original split, accepted unique rows, final point count n and ten engineered features. Depth and contrasts here are fractional, while ppm is catalogue metadata. The classifier uses an explicit allowlist.
* **metrics.csv** stores each seed and ensemble, including confusion counts, operating points and both PR area and AP. **predictions.csv** includes exploratory and in-sample outputs. Only test and external splits measure held-out performance. The split named val determines thresholds.
* **history.csv**, **benchmark.csv**, **intervals.csv**, **risk.csv** and **compression.csv** contain measured quantities. Neural timing includes fit and checkpoint writes. Throughput uses ten full-cohort batches after warmup and includes output transfer. Peak memory is PyTorch allocated memory, not all GPU processes.
* **search.csv** has up to five period hypotheses per test star. Compare only rank one for the primary metric. **injections.csv** and **injection_pr.csv** are entirely separate simulations.
* The five demo curves are selected by high measured S/N within each available held-out mission/class and the unresolved group. They are illustrations, not a random sample. The application also supports the full local cache. Models and timings can vary with library versions, hardware and parallelism. The static report describes the published run.
