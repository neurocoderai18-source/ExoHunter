# ExoHunter

**What happens to a faint transit when a neural network stores its weights in four bits?**

[Read the V2 study](docs/research_v2.pdf) · [Markdown report](docs/research_v2.md) · [Reproduce V2](docs/reproduction_v2.md) · [Measurements](results/v2/) · [Archive manifests](data/v2/) · [Figures](figures/v2/)

ExoHunter is an independent, AI-assisted student study of public NASA Kepler and TESS light curves. **Blind search** estimates a period from time and flux alone. **Candidate vetting** uses the supplied period, epoch and duration to ask whether a folded event resembles a labelled planet. Neither task confirms a planet. There is no NASA affiliation or endorsement.

![Measured positive fraction by nominal transit depth and weight representation](figures/v2/06_precision.png)

At the original decision threshold, reconstructed INT4 weights lost nine of 270 weak synthetic detections relative to FP32. Strong-signal recall stayed at 98.1%. The paired difference in recall changes was **−3.33 percentage points** (95% host bootstrap interval −5.19 to −1.48). The experiment used 30 real stellar backgrounds. INT4 cut the five-network parameter payload from 154,260 to 23,220 bytes. Inference used reconstructed floating-point weights and showed no speedup. [Paired changes](results/v2/contrasts.csv) · [Timing and error](results/v2/runtime.csv)

## What changed in the follow-up?

| Experiment | Result | Scope |
|---|---|---|
| [Longer coverage](results/v2/search_summary.csv) | 13, 16 and 19 direct period matches out of 25 | Same confirmed hosts across Q3, Q3 + Q4 and Q2–4. Filtered BLS, 1% tolerance, before strength cuts. |
| [Blind versus supplied timing](results/v2/recovery.csv) | At 100 ppm, 13/90 versus 77/90 | Synthetic signals on Kepler backgrounds. Without injections, 33/90 searches triggered and 19/90 folds classified positive. |
| [External validation](results/v2/paired.csv) | 62.4% accuracy on 149 new TESS hosts | The original 55 reached 78.2%. These populations are reported separately. |
| [Selective prediction](results/v2/calibration.csv) | 67.4% accuracy on the 92/149 retained new TESS events | 61.7% coverage at 0.80 confidence. Kepler temperature scaling changed Brier score only from .265 to .263. |
| [Model comparison](results/v2/paired.csv) | Dual CNN minus random forest PR area +.00082 | The historical Kepler 95% paired interval spans −.062 to +.064. No reliable winner on this measure. |

The cumulative archive contains **1,536 verified FITS products and 9,643,430 raw rows** before exclusions. The retained panels contain **1,388 distinct hosts**, including 37 unresolved candidates. The follow-up reused the original five checkpoints and added disjoint Kepler calibration and evaluation panels.

## Try the research dashboard

Install [the dependencies](docs/reproduction_v2.md), then run `python -m streamlit run app.py`. The ten workspaces use cached examples offline. In Precision Lab, change the radius, geometry, noise and weight representation. The live prediction changes while the measured recovery curves stay fixed. Stellar Explorer links real events to their archive records.

![Precision Lab with a synthetic light curve and measured performance](docs/precision_lab.png)

## Historical V1 study

The following results refer only to the [original snapshot](https://github.com/neurocoderai18-source/ExoHunter/tree/4dde6d799aa1e4383bdb08fc6a793e939650f46e). The follow-up above keeps these figures and measurements intact.

**Can a network trained on one quarter of Kepler photometry recognize planet-like events from a different telescope?**

[Research report](docs/research_report.pdf) · [Methods](docs/research_report.md) · [Reproduce the study](docs/reproduction.md) · [Results](results/metrics.csv) · [Archive manifest](data/source_manifest.csv)

ExoHunter is an independent student research project using public NASA Kepler and TESS observations. It has no affiliation with or endorsement from NASA. It investigates candidate vetting and blind period recovery. It cannot confirm a planet.

![Kepler K00183.01 across one orbit and around transit](figures/07_views.png)

For K00183.01, a search using time and flux alone found a period of **2.68418 days**. The archive gives 2.68433 days. Across all 83 confirmed Kepler test hosts, the strongest peak recovered only 38 periods within 1%. Supplying an event's known timing makes classification a different, easier question.

## Results on unseen stars

All six methods used the same 155 Kepler test hosts. The table shows five-run ensembles. Validation balanced accuracy determined each operating threshold. PR area uses trapezoidal integration. [Per-seed metrics](results/metrics.csv) also include average precision, specificity, MCC, confusion counts and error rates.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | PR area |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | .723 | .710 | .685 | .892 | .775 | .713 |
| Random forest | .755 | .758 | .808 | .711 | .756 | .867 |
| MLP | .768 | .770 | .813 | .735 | .772 | .850 |
| Global CNN | .748 | .747 | .762 | .771 | .766 | .817 |
| Local CNN | .768 | .762 | .753 | .843 | .795 | .815 |
| **Dual CNN** | **.832** | **.824** | .788 | **.940** | **.857** | **.868** |

The dual ensemble recovered 78 of 83 confirmed signals and misclassified 21 of 72 false positives. The [host bootstrap](results/intervals.csv) gave 95% intervals of .774–.890 for accuracy and .774–.943 for PR area. The forest and dual model were nearly tied in PR area. Across single runs the forest averaged .861 and the dual model .839. These data do not establish a general advantage for deep learning.

## Explore the observations

The Streamlit app includes five real examples and a separate masked background for synthetic injections. It runs without downloading the full archive. Switch off the demo toggle after local preprocessing to explore the full study cohort.

| Mission overview | Blind search and folded signal |
|---|---|
| ![Streamlit overview](docs/overview.png) | ![Period search](docs/search.png) |

### Quick start

Use Python 3.12 in a clean checkout. PowerShell commands for the CPU demo and tests follow.

~~~powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py -m pytest -q
& $py -m streamlit run app.py
~~~

Run **python main.py all --frozen --reuse** from the activated environment to reconstruct the study. For a fresh pilot in a separate checkout use **python main.py all --limit 40**. These commands regenerate the active manifests and outputs. See the [step-by-step guide](docs/reproduction.md) for CUDA installation, search controls, caching and stage commands. CI runs offline tests after dependency installation.

## Data and protocol

[Archive TAP](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html) supplied the [KOI](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html) and [TOI](https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html) rows. Astroquery retrieved calibrated [Kepler Q3 long cadence](https://doi.org/10.17909/T9GK5Q) and [TESS Sector 1 two-minute](https://doi.org/10.17909/t9-nmc8-f686) light curves through [MAST](https://archive.stsci.edu/). The [selection](data/selection.csv) and [split manifest](data/split_manifest.csv) retain the event and host separately.

* **1,303 attempted products** yielded 1,146 checksum-verified FITS files (621.16 MB) with 5,871,850 rows. There were 157 download failures and one inadequate-coverage exclusion.
* **1,145 hosts** contributed one event each and 4,075,731 final points. The 1,108 labelled events comprise 579 confirmed planets and 529 archive false positives. The remaining 37 unresolved KOIs received exploratory scores only.
* **Kepler** supplies 738 training, 160 validation and 155 test stars. **TESS** contributes 32 CP and 23 FP hosts for external evaluation. Positional matching excludes overlaps within 60 arcseconds.
* The short-period sample uses 0.6–12 days and durations of 1–8 hours, with additional duty-cycle and coverage checks. It overrepresents well-characterized short-period objects. Its class frequency cannot estimate occurrence rates.

## From photons to a score

1. Validate mission-specific BKJD or BTJD, reject flagged cadences, remove invalid values and duplicates, and aggregate TESS to approximately 30 minutes.
2. Normalize by median flux and divide by a gap-aware two-day median trend. Estimate depth as (Fout − Fin)/Fout. Its square root approximates the radius ratio under full overlap, uniform brightness and negligible dilution.
3. Run [Box Least Squares](src/search.py) independently on time and flux. Compare the ranked peaks with the catalogue only afterward.
4. For candidate vetting, compute phase φ = ((t − t₀ + P/2) mod P)/P − 0.5 with the **catalogue** period, epoch and duration for the fold and window. Form two median-binned arrays with explicit coverage masks. Classical methods instead use ten features including odd-even contrast, duration and secondary eclipse evidence.
5. The [dual network](src/models.py) combines 2 × 301 and 2 × 61 inputs. Each encoder uses 8, 16 and 16 channels, ReLU, two max pools and adaptive pooling. The 192 combined features feed a 24-unit layer, dropout and a binary logit. Each model has **7,713 parameters**. Five dual fits took 26.79 seconds in total on an RTX 4050 Laptop GPU.

![Illustrated dual architecture](figures/08_architecture.png)

## What the controls showed

| Experiment | Finding |
|---|---|
| [Blind search](results/search.csv) | 38 direct, one harmonic and 44 misses on confirmed hosts. Periods also matched 45 of 72 false positives directly. |
| [Synthetic injections](figures/15_depth.png) | 1,440 trials on 30 masked Kepler backgrounds. At 100 ppm the model flagged 72.8%, but it also flagged 23.9% of zero-depth controls. This measures known-phase response, not blind sensitivity. |
| [External transfer](figures/16_transfer.png) | Fixed dual weights and threshold gave .782 balanced accuracy on TESS versus .824 on Kepler. Mission, population and label selection all changed. |
| [Uncertainty](figures/18_reliability.png) | A confidence requirement of .80 retained 83 of 155 Kepler cases at 95.2% accuracy, with four errors. Calibration error rose from .072 to .226 on TESS. |
| [Occlusion](figures/19_occlusion.png) | Masking central local bins changed scores more than masking outer bins on average. This is a model diagnostic. |
| [Compression](results/compression.csv) | FP16 halved parameter bytes with unchanged decisions on 155 test cases and 540 weak injections. Median batch latency was 5.39 ms versus 5.32 ms in FP32. |

[All 22 figures in PNG and PDF](figures/) · [Raw scores](results/predictions.csv) · [Learning curves](results/history.csv) · [Compute measurements](results/benchmark.csv)

## References and disclosure

The dual representation draws on [Shallue and Vanderburg (2018)](https://doi.org/10.3847/1538-3881/aa9e09). The independent period search uses the approach of [Kovács, Zucker and Mazeh (2002)](https://arxiv.org/abs/astro-ph/0206099). The [report](docs/research_report.md) gives data acknowledgements, assumptions and threats to validity.

OpenAI Codex assisted with implementation, local execution, experiments, testing, documentation and publication. This is an unreviewed student project. Model scores indicate similarity to archive classes and do not establish planetary existence.
