# ExoHunter: Evaluating Dual-View Neural Networks for Exoplanet Transit Classification, Weak-Signal Recovery and Cross-Mission Generalisation

## ExoHunter

### Dual-view classification, weak signals and cross-mission transfer

Technical research report  •  Independent student project  •  AI-assisted implementation and analysis

### Abstract

We tested whether two phase-folded views help a compact convolutional network distinguish confirmed transit events from archive false positives. The sample contains 1,145 unique hosts, including 1,090 from Kepler and 55 from TESS. Five dual-view networks produced a precision–recall area of 0.868 on 155 held-out Kepler hosts. The highest observed PR area was 0.868 for dual. The dual ensemble achieved 0.782 balanced accuracy on TESS without retraining.

A separate blind search recovered 38/83 confirmed periods directly. On masked observations without an added signal, the classifier returned a positive decision in 23.9% of trials. These tasks require different interpretations. The study establishes neither a new detection threshold nor the existence of a planet.

![Figure 1. Same held-out hosts and validation-only thresholds for the four displayed ensembles.](../figures/22_summary.png)

### Research questions

Does adding a second view improve vetting? Does the decision change as synthetic depth decreases? How much transfers to another mission? Can uncertainty identify mistakes? Do attribution and reduced precision reveal failure modes?

## Scientific background and related work

### Introduction

A transiting companion removes light from the visible stellar disk. Orbital repetition provides a way to distinguish coherent dips from fluctuations, but an eclipsing binary, an unresolved neighboring source or a systematic error can also produce repetition. Confirming a planet requires independent physical validation.

### Two tasks with different inputs

Kovács, Zucker and Mazeh (2002) introduced a box-fitting search for periodic transits. For a fixed set of in-transit samples, the least-squares levels are the means inside and outside the box. With equal independent noise σ, the standard error of their difference is σ sqrt(1/n_in + 1/n_out). Scanning across periods, epochs and durations changes both sets. A strong maximum after many trials does not supply a false-alarm probability.

Shallue and Vanderburg (2018) used complementary folded representations for candidate ranking. Their global representation preserves context while a magnified local view resolves the central dip. We adapt the idea to sparse single-quarter input with smaller encoders, explicit bin occupancy and fixed amplitude scaling. Differences in labels, data volume and selection rule out direct comparison with their reported results.

![Figure 2. Observed K00183.01 at two scales. Points summarize occupied bins of the same event.](../figures/07_views.png)

A global view may show a second minimum near the phase boundaries. A local view describes sharpness and symmetry. Neither retains complete chronological order. The tabular baseline separately measures alternating depths.

## Data provenance and sample design

### Archive snapshot

NASA Exoplanet Archive TAP supplied cumulative KOI and TOI metadata on 2026-12-18 UTC. We used koi_disposition for Kepler and TFOPWG CP and FP for TESS. Known-planet, ambiguous, candidate and false-alarm TOI codes were outside the comparison. KOI candidates remain available for exploration. These are follow-up classifications with different selection functions across missions.

Astroquery fetched MAST long-cadence Kepler Q3 and two-minute TESS Sector 1 light curves. Source records contain original URIs, selected targets, release information, byte hashes and timestamps. The selected TOIs were cross-matched to eligible KIC coordinates with a 60 arcsec exclusion radius. No proper-motion propagation was applied. The smallest retained separation was 68.68 degrees.

### Selection before preprocessing

Keep periods of 0.6–12 days, durations of 1–8 hours and duration below one sixth of the orbit. Require coordinates, epoch and a usable disposition. Sort event IDs, shuffle with seed 713 and retain one event per host before imposing Kepler class quotas. In each class allocate 14, 3 and 3 per block of 20 to train, validation and test. This prevents splitting a mixed host but discards additional events. TESS is entirely external.

| Partition | Confirmed | False positive | Unresolved | Total |
|---|---|---|---|---|
| explore | 0 | 0 | 37 | 37 |
| external | 32 | 23 | 0 | 55 |
| test | 83 | 72 | 0 | 155 |
| train | 379 | 359 | 0 | 738 |
| val | 85 | 75 | 0 | 160 |

Of 1,303 requested products, 157 failed to download and 1 failed coverage or preprocessing checks. The 1,146 downloaded files contain 5,871,850 rows and occupy 621.2 MB. Retained hosts contributed 5,015,989 unique valid cadences and 4,075,731 analysis points after binning, clipping and gap handling. We count 1,108 labelled events and 37 unresolved events. Repeated dips are measurements of an event.

### Selection effects

Equal requested class counts do not reproduce survey prevalence. Available products, higher signal-to-noise follow-up, single-window coverage and exclusion of uncertain cases bias this benchmark. An archive false positive can be a real stellar eclipse or a contaminating signal. No subclass labels were inferred.

## Photometry and mathematical foundations

### From FITS rows to a continuum

The TIME column is in TDB days. Kepler uses BKJD = BJD − 2454833 and KOI time0bk is already relative. Subtract 2457000 from TOI transit midpoint to obtain BTJD. Reject mismatched references. Keep finite times and positive finite PDCSAP rates and errors in electrons per second with SAP_QUALITY or QUALITY equal to zero. Keep one row per unique time.

Kepler integrates for approximately 29.4 minutes. Average TESS in 30-minute intervals with at least eight valid samples. Combine independent errors in quadrature divided by count. Normalize F by its median. Break at gaps above six hours, skip segments below 20 samples, and divide by a centered two-day rolling median requiring ten points. Remove high excursions above ten robust scales while retaining dips. The scale is bounded below by the median normalized error.

![Figure 3. Quarter photometry, estimated baseline and relative flux after division.](../figures/03_cleaning.png)

### Depth and phase

Depth δ = (Fout − Fin) / Fout. For a fully overlapping opaque disk, uniform brightness and no blending, Rp/Rs ≈ sqrt(δ). Limb darkening, dilution and grazing geometry break this approximation. Phase φ = ((t − t0 + P/2) mod P)/P − 0.5. Incorrect periods smear minima. A controlled 3,000 ppm, four-hour injection tests preservation within 350 ppm and 10% of the original half-depth sample count. One controlled case cannot establish general preservation.

## Representations and training

### Tabular and convolutional inputs

Tabular features are the median dip, catalogue duration, depth times sqrt(in-transit count) divided by robust scatter, left-right contrast, separate core-to-edge contrasts, out-of-transit MAD scale, odd-even difference, secondary depth and square-root depth proxy. A local baseline uses samples one to 2.4 durations away. The S/N proxy ignores correlated noise. Training medians impute missing features. Apply asinh and training-only standardization before logistic regression, a 200-tree forest or a 32–16 MLP.

Bin median flux into 301 global bins across a cycle and 61 local bins across five durations. Transform to asinh((1 − flux)/0.0005) to compress extreme depths. An empty bin receives zero and a zero occupancy flag. Observed bins have occupancy one. No target names, catalogue depths, disposition-derived scores or flags enter the models. The known ephemeris and fitted duration make this candidate vetting.

![Figure 4. The global and local branches have separate weights. The dual model has 7,713 parameters.](../figures/08_architecture.png)

### Optimization

Each encoder uses padded convolutions of widths 5, 5 and 3, ReLU, two stride-two pools and six adaptive averages. The head has 24 hidden units with 30% dropout and one logit. Single branches have 3,881 parameters. AdamW uses learning rate 0.003 and batches up to 32 with positive-weighted binary cross entropy. Stop after nine stale epochs or 60 epochs and restore the best validation checkpoint.

## Kepler candidate vetting

### Experimental methodology and statistical analysis

Seeds 7, 19, 41, 67 and 101 vary training randomness with a fixed partition. Deterministic logistic fits can repeat. Average scores within model family. Maximize validation balanced accuracy on a 0.05–0.95 grid in steps of 0.01, favoring the point nearest 0.5 on ties. Lock the rules for both test sets. PR area uses trapezoids. Average precision, MCC, specificity and error rates are provided separately in results/metrics.csv.

| Model | Accuracy | Balanced | Precision | Recall | F1 | PR area |
|---|---|---|---|---|---|---|
| Logistic | 0.723 | 0.710 | 0.685 | 0.892 | 0.775 | 0.713 |
| Forest | 0.755 | 0.758 | 0.808 | 0.711 | 0.756 | 0.867 |
| Mlp | 0.768 | 0.770 | 0.813 | 0.735 | 0.772 | 0.850 |
| Global | 0.748 | 0.747 | 0.762 | 0.771 | 0.766 | 0.817 |
| Local | 0.768 | 0.762 | 0.753 | 0.843 | 0.795 | 0.815 |
| Dual | 0.832 | 0.824 | 0.788 | 0.940 | 0.857 | 0.868 |

On 155 hosts, the dual ensemble assigned 78 true positives, 51 true negatives, 21 false positives and 5 false negatives at a threshold of 0.45. Its ROC area was 0.891. The observed dual minus forest PR-area difference was +0.001. The comparison mixes architecture with input information.

Across individual seeds, dual PR area averaged 0.839 with sample SD 0.024. A 1,000-draw percentile host bootstrap for the ensemble gave 95% intervals of 0.774–0.890 for accuracy and 0.774–0.943 for PR area. These condition on the fitted models and omit retraining and label uncertainty. No pairwise significance claim follows.

![Figure 5. Validation losses select the saved checkpoints. Held-out labels never drive early stopping.](../figures/09_learning.png)

## Blind period recovery

### A search independent of the catalogue fold

Run Astropy BoxLeastSquares on cleaned times and flux with a fixed per-curve MAD noise scale. Search 0.6–12 days at trial widths 1.2, 2.5, 4, 6 and 8 hours with frequency factor 5 and oversampling 5. Require at least three distinct cycles with samples in the box. Keep up to five peaks separated by 1% in period. No significance threshold was calibrated. Additional peaks are ranked alternatives.

![Figure 6. The vertical marker is the selected blind peak. The catalogue value is shown for comparison.](../figures/05_periodogram.png)

The first peak matched 38/83 confirmed events (45.8%) within 1% relative error. Another 1 (1.2%) matched 1/3, 1/2, 2 or 3 times the period within the same tolerance. The remaining 44 missed both criteria. Median absolute relative error across confirmed hosts was 10.489%.

Among 72 false positives, 45 also had directly recovered periods. A repeating eclipse can be periodic and still have a nonplanetary origin. Misses can reflect low amplitude, gaps, competing variability or other signals on the same host.

## Weak-signal controls

### Synthetic experiment on real noise backgrounds

Use 30 held-out confirmed hosts ordered by KIC. Mask within ±one duration of each known KOI center, add 0 or 300 ppm Gaussian noise, inject an exposure-averaged trapezoid before cleaning, then fold on its known period. Trial period/duration pairs are 1.7 d/2 h, 4.3 d/3 h and 8.1 d/4 h. Seven subexposures approximate integration. The ingress fraction is sqrt(depth) clipped to 0.07–0.25. These are synthetic approximations with no limb darkening.

![Figure 7. Every nonzero depth has a matched no-injection observation with identical noise and phase.](../figures/15_depth.png)

The model called 23.9% of controls positive. At 50, 100 and 200 ppm, recall was 46.7%, 72.8% and 93.3%. At 5,000 ppm it was 100.0%. High positive rates alone can reflect a bias toward calling quiet curves planet-like. These results cannot define a reliable minimum detectable depth.

Of 1,440 trials, seven eighths include an injection. Precision depends on this artificial prevalence. The simulation PR curve is in results/injection_pr.csv. Repeated trials share backgrounds and do not provide independent stars. Gaps from masking, remaining stellar variation and upstream pipeline corrections all limit the experiment.

## TESS and uncertainty

### External evaluation without fine-tuning

| Model | Accuracy | Balanced | Precision | Recall | F1 | PR area |
|---|---|---|---|---|---|---|
| Logistic | 0.564 | 0.533 | 0.605 | 0.719 | 0.657 | 0.744 |
| Forest | 0.691 | 0.710 | 0.826 | 0.594 | 0.691 | 0.786 |
| Mlp | 0.691 | 0.692 | 0.759 | 0.688 | 0.721 | 0.774 |
| Global | 0.655 | 0.679 | 0.810 | 0.531 | 0.642 | 0.782 |
| Local | 0.691 | 0.667 | 0.703 | 0.812 | 0.754 | 0.823 |
| Dual | 0.782 | 0.782 | 0.833 | 0.781 | 0.806 | 0.788 |

TESS balanced accuracy changed by -0.042 for the dual model. Its PR area changed by -0.079. The TESS sample contains 32 CP and 23 FP events. Different prevalence, observing length, photometric noise and follow-up histories confound the contrast. One sector cannot represent all TESS observations.

![Figure 8. A calibrated score follows the diagonal. Sparse bins can fluctuate substantially.](../figures/17_reliability.png)

For dual predictions, ten-bin expected calibration error was 0.072 on Kepler and 0.226 on TESS. Brier scores were 0.126 and 0.215. We report binary entropy in bits and population SD across seed scores. Confidence is the mean score assigned to the chosen class. Requiring 0.80 retained 83/155 Kepler cases with 95.2% accuracy and 4 high-confidence errors. Scores are uncalibrated.

## Errors, attribution and precision

### Error analysis

Two high-confidence Kepler errors were K03847.01 (label 0, score 0.920), K02609.01 (label 0, score 0.902). A folded signal can resemble an event in the opposite archive class. The plots do not establish the physical reason for these errors.

![Figure 9. Warm shading means replacing observed flux with the continuum reduced the ensemble score.](../figures/19_occlusion.png)

Occlude 13 global or five local bins at a time and leave occupancy fixed. Average absolute score changes across central local bins 25–35 were 0.1425, versus 0.0054 in the outermost 12 bins on each side. Near the global phase boundary the mean was 0.0144. This measures sensitivity to artificial replacements, without establishing physical causality.

### Compute and compression

Five dual training runs took 26.8 s in total on an RTX 4050 Laptop GPU. With FP32 and FP16 inputs and weights, ensemble storage fell from 154,260 to 77,130 parameter bytes. Median synchronized batch times were 5.32 and 5.39 ms after ten warmups and 40 timed runs. Decisions agreed on 100.0% of test stars. Recall at 50–200 ppm was 70.93% and 70.93%. Kernel accumulation may use higher precision. No INT8 claim is made.

## Limitations and references

### Threats to validity

A single quarter and sector constrain repeat counts. Classification conditions on archive fits that use more observations than the network sees. Confirmation and follow-up selection favor certain stars. A different population can change precision, calibration and the apparent difficulty of the task. Quality filtering can preferentially remove difficult sources. Similar missions and shared catalogue procedures limit independence beyond a positional host exclusion.

### Conclusion and future work

The highest observed Kepler PR area was 0.868 for dual. The dual model's 0.868 area quantifies ranking within a curated sample. Control responses limit interpretation as a detector. Future work should use an untouched multi-quarter and multi-sector benchmark, a matched-feature baseline, quiet negative stars and an end-to-end injection study with blind search and limb darkening.

### References

G. Kovács, S. Zucker and T. Mazeh (2002). A box-fitting algorithm in the search for periodic transits. Astronomy & Astrophysics 391, 369–377. https://doi.org/10.1051/0004-6361:20020802

C. J. Shallue and A. Vanderburg (2018). Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90. The Astronomical Journal 155, 94. https://doi.org/10.3847/1538-3881/aa9e09

NASA Exoplanet Archive. KOI cumulative table https://doi.org/10.26133/NEA4 and TOI column definitions https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html

MAST Kepler Q3 long cadence https://doi.org/10.17909/T9GK5Q and TESS two-minute light curves, Sector 1 https://doi.org/10.17909/t9-nmc8-f686

### Acknowledgements

NASA funded the Kepler and TESS missions through the Science Mission Directorate and the Explorer Program, respectively. We acknowledge both mission teams, TFOP and the NASA Exoplanet Archive, operated by Caltech for NASA under the Exoplanet Exploration Program. MAST at STScI supplied the observations. AURA operates STScI for NASA under contract NAS5-26555.

This independent student project has no NASA affiliation or endorsement. OpenAI Codex assisted with implementation, execution, testing, analysis and writing. The report has not undergone peer review.
