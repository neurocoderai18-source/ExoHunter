# Reproducing the follow-up

Use a separate working copy for experiments. Commands below use PowerShell from the repository root. The published [run record](../results/v2/run.json) lists software versions and SHA-256 digests of key inputs. Text hashes use LF newlines. The [protocol](../v2/protocol.json) records choices including seeds, cuts, windows and the injection grid. Some choices are fixed in code. Treat this file as a record of the published experiment when changing settings.

## Offline demonstration and tests

~~~powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pytest -q
& $py -m streamlit run app.py
~~~

For CPU use the PyTorch index ending in /cpu. Tests use the committed results and five networks in results/demo.pt. The measured FP16 experiment requires CUDA. The interactive example uses local tensors, so its scores can differ slightly from GPU results. Dashboard examples, the 12-page [report](research_v2.pdf) and the published measurements need no archive access. Stop Streamlit before using the same terminal.

## Frozen reanalysis

Budget about 1.01 GB for the original and additional FITS files together, plus processed arrays, metadata, packages and build caches. The follow-up added 388,877,760 bytes of FITS data. CUDA packages can require several additional GB. Check available disk and virtual memory first. Run with normal Python assertions enabled.

~~~powershell
& $py main.py download --frozen
& $py main.py prepare
& $py -m v2.run all
~~~

Skip the first two commands on an already verified, prepared V1 checkout. The original training stage is unnecessary. The V2 entry point runs the stages below in separate processes with one thread per numerical library and two workers for expensive searches. To rerun a single stage use, for example, `python -m v2.run plots`. These stages refresh derived results and figures in place. The Markdown and PDF are static records of the published run.

| Stage | Inputs and outputs |
|---|---|
| archive | Reuse or fetch successful MAST products in data/raw/v2 with four download workers and bounded retries. Check each digest against data/v2. A mismatch stops replay. |
| audit | Check historical headers, hashes, split records, cleaned held-out curves and view construction. With original TAP bytes available, verify the catalogue digests and fields. Otherwise check the frozen event records only. |
| kepler, tess | Clean each window independently, reject poor coverage and construct panels. See the coverage logs under results/v2 for exclusions. |
| development | Compare search variants on V1 validation data. |
| trials | Search the matched panel and synthesize the paired trials. Cached searches and injections in data/processed/v2 assume the same protocol and inputs. Use a clean cache in a separate clone after changes. |
| evaluate | Replay the five CNNs, refit the five forests on V1 training data, score all representations and fit temperature on the 45 calibration hosts. Runtime varies by hardware. CPU replay omits FP16, so its regenerated tables will differ from the published four-mode test fixture. |
| summaries, plots | Derive per-seed summaries, search and transfer diagnostics, and eleven PNG/PDF pairs from measured records. |

## Reading the tables

In results/v2, test and external denote the exposed V1 Kepler and TESS panels. The new Kepler roles windows_1, windows_2 and windows_3 mean Q3, Q3 plus Q4 and Q2 through Q4 respectively. The same 49 hosts recur. The role new_tess uses 149 different hosts from Sectors 2–9. Each synthetic host contributes three geometries and seven depths including zero. The three null folds share a time series. Do not resample the 630 rows independently.

The direct column in search_summary.csv counts first-peak period matches. The recovered column additionally requires the method's strength cut. Flagged counts all triggers. Catalogue false positives can have real periodic eclipses. Use no-injection backgrounds to examine false alarms separately. In recovery.csv each positive depth is evaluated alongside the same controls. Wrong-period triggers count against identification precision. The artificial class proportions affect precision.

Use paired.csv for CNN and forest contrasts, contrasts.csv for within-host precision changes, window_changes.csv for matched observing spans, seeds.csv for training variation and risk.csv for confidence rankings. The two bootstrap routines use different fixed seeds and can differ by a discrete endpoint. Quoted model intervals use paired.csv.

For a new selection, `python -m v2.archive --select` requires the historical raw TAP tables and rebuilds the V2 lists and manifests. Use an isolated checkout. Live catalogues and MAST products can change. A new sample requires a new analysis and independent evaluation plan.
