# ExoHunter: Cross-Mission Generalisation and Numerical Precision Sensitivity in Exoplanet Transit Classification

## ExoHunter V2

### Numerical precision and transfer across space telescopes

Independent student research  •  Technical validation study  •  AI-assisted implementation

### Abstract

We evaluated five frozen dual-view networks on public NASA photometry and physically simulated dips. Reconstructing four-bit weights reduced recall by 3.33 percentage points on weak injections and by zero on strong injections. A paired bootstrap over 30 stellar backgrounds placed the difference in changes between −5.19 and −1.48 points. Half precision preserved all tested weak decisions. This result concerns one coding scheme and operating threshold.

Among 25 new confirmed hosts, filtered Box Least Squares matched 13 periods from one quarter and 19 from three. Known-event classification on 149 new TESS stars reached 62.4% accuracy, compared with 78.2% on the original 55. Temperature scaling gave little improvement. These are tests of signal processing and candidate ranking. No planet is independently confirmed.

![Figure 1. Each comparison holds host membership fixed. Synthetic and genuine outcomes are kept separate.](../figures/v2/11_findings.png)

### Research questions

Can longer coverage reduce period errors? Does a physical template improve ranking? Do smaller weight representations preserve the faintest signals? Can confidence measured on Kepler guide decisions on TESS?

## Background and scientific audit

### Introduction and related work

A short drop in stellar light can come from a transiting planet, an eclipsing binary, intrinsic variation or contamination. A period search estimates repetition without event timing. A vetter can start with an estimated period, epoch and duration. An independent planet assessment requires additional evidence.

Box Least Squares fits an in-box and an out-of-box level (Kovács et al., 2002). Transit Least Squares uses a more physical shape (Hippke and Heller, 2019). The two-view network follows the complementary scales of Shallue and Vanderburg (2018). We use Kreidberg’s batman model for a controlled signal. Guo et al. motivate validation-based temperature scaling. Jacob et al. distinguish integer execution from low-bit storage. Our contribution is a paired empirical comparison in this sample. We claim no priority.

### What was independently checked

The V1 base was commit 4dde6d7. We checked the two TAP CSV hashes and all 1,146 successful FITS hashes, compared target headers and reconstructed catalogue periods, epochs, durations and numerical labels. Fresh preprocessing of all 210 original held-out targets reproduced the stored curves and both input views. Replaying five dual networks and rebuilding the forests matched the published ensemble scores within 0.000003.

No host identifier, name, confirmation flag or disposition enters the ten-feature matrix or the two CNN tensors. V1 split assignment follows one randomly selected event per host in class-stratified blocks. Imputation and tabular scaling use training stars. The labels reflect follow-up selection. Catalogue duration enters both the engineered features and the local window. Occupancy patterns may encode period and data availability.

### Corrections to interpretation

A training-only logistic probe using point count and fractions of filled bins reached ROC areas of 0.548 on historical Kepler and 0.665 on new TESS. A coverage shortcut is plausible. This test cannot establish how much a network used it. Period matching among negatives is reported separately from detector triggers. We retain raw peak matches for comparability and add explicit strength screens. Non-detections, trial dependence and coverage accompany the corresponding rates.

The V1 test labels were already visible. Original Kepler and Sector 1 results are retrospective. Additional stars had no V1 target-level exposure. Design choices and label filters still reflect knowledge of the original experiment.

## Archive selection and preprocessing

### Independent host panels

NASA Exoplanet Archive TAP snapshots supplied cumulative KOI and TOI data. Kepler uses CONFIRMED and FALSE POSITIVE in koi_disposition. TESS uses TFOPWG CP and FP only. The surveys’ follow-up histories differ. We retained periods of 0.6–12 days, durations of 1–8 hours and duty cycles below one sixth. Catalogue periods restrict cohort eligibility but never enter a blind period grid or peak ranking.

Exclude previously sampled hosts, shuffle sorted events with seed 821 and choose one eligible event per host. Reject angular separations within 60 arcsec from earlier selections or other new hosts. Cross-matching uses static coordinates. The first 24 of 60 per Kepler class supplied separate calibration candidates. Remaining hosts were requested in Q2, Q3 and Q4. TESS sectors 2–9 use the first listed qualifying sector per new TIC, with a maximum of 155 stars.

| Panel | Positive | Negative | Total | Use |
|---|---|---|---|---|
| V1 Kepler test | 83 | 72 | 155 | Replay |
| Calibration | 24 | 21 | 45 | Temperature |
| Fresh Kepler | 25 | 24 | 49 | Matched test |
| V1 TESS | 32 | 23 | 55 | Replay |
| TESS S2–9 | 72 | 77 | 149 | External |

MAST supplied 241 of 264 additional Kepler products and all 149 TESS requests. The extra 388.88 MB contain 3,771,580 rows. Fourteen Kepler windows failed coverage. A complete three-quarter panel was required, leaving 192 used new Kepler products. Including historical downloads gives 1,536 products, 9,643,430 original rows and 1,388 retained hosts. This count includes 37 unresolved V1 candidates.

### Processing within each window

Check TDB and the FITS reference. Keep KOI epochs in BKJD. Convert TOI BJD to BTJD by subtracting 2457000. Use positive finite PDCSAP flux and errors with zero quality flags, remove duplicate times and bin two-minute TESS samples into 30-minute intervals with eight or more good samples. Divide by the window median and a centered two-day median split at six-hour gaps. Reject extreme positive excursions. Require at least 60% coverage and spans of 65 days for Kepler or 18 days for TESS. Sort cleaned windows and reject overlap.

## The blind search and its failures

### Fixed criteria and development sample

Use the highest-ranked period. Direct recovery requires |Pest / Ptrue − 1| ≤ 0.01. Check 1/3, 1/2, 2 and 3 times the archive value separately, each with the same fractional tolerance. Top-five recovery is diagnostic. On 12 confirmed V1 validation hosts, the direct match plus strength screen succeeded for seven standard BLS searches, six filtered BLS and six TLS. Twelve validation negatives were also processed. All methods continued to the fresh comparison.

V1 BLS tests 1.2, 2.5, 4, 6 and 8 hours. Filtered BLS divides by an additional gap-separated 61-point median, removes isolated dips deeper than seven robust scales without neighboring support and uses six widths including two and three hours. A logarithmic grid limits endpoint drift per step to about 0.033 day. The filter can suppress short real events. Both BLS searches require three sampled cycles.

![Figure 2. A weak signal and strong stellar variation can both be present. Labels indicate associations.](../figures/v2/02_diagnostics.png)

Of 83 original confirmed signals, 38 matched directly, one was harmonic and 44 missed. Of the 45 non-direct outcomes, 29 had estimated S/N below 7.1 and 16 had trend scatter above three times residual scatter. One lost over 20% of expected cycles and two lay near search edges. None had fewer than three sampled cycles. Fifteen matched in the top five. Timing errors, other signals and detrending remain possible explanations.

## One quarter versus three

### Matched searches

TLS used a default stellar prior, oversampling factor two, duration step 1.2 and minimum depth 20 ppm with a three-transit grid constraint. Across 25 fresh confirmed stars, all three methods recovered 13 first peaks directly from Q3. Standard and filtered BLS each found one additional harmonic. TLS found none. Requiring BLS depth S/N ≥ 7.1 or TLS SDE ≥ 7 left 11, 10 and 12 direct matches for standard BLS, filtered BLS and TLS. These thresholds are heuristic and their false-alarm probabilities differ.

Among 24 archive negatives, the same screens triggered 21, 20 and 22 times, respectively. A bona fide binary eclipse may be easy to detect. These rates reflect event selection, not quiet-star false-alarm probabilities. Some deep eclipses raised TLS mean-normalization or ancillary noise warnings. We use the recovered periods and SDE, not those ancillary noise estimates.

![Figure 3. Q3 is the anchor, followed by Q3 plus Q4, then independently normalized Q2 through Q4.](../figures/v2/01_windows.png)

Filtered BLS directly matched 13, 16 and 19 of 25 periods. The paired three-minus-one change was +24 percentage points (95% interval +8 to +40). Median relative error fell from 0.815% to 0.010%. Median confirmed-host S/N rose from 6.39 through 8.67 to 10.81. Among 21 catalogue depths below 500 ppm, direct matches rose from nine to 12 to 15. Classification accuracy peaked at two quarters. Longer coverage alone cannot correct a mismatched representation.

## Network and statistical comparison

### Known-event classification

With φ = ((t − t0 + P/2) mod P)/P − 0.5, form median flux in 301 global and 61 local bins. The local view spans five catalogue durations. Each tensor pairs asinh((1 − flux)/0.0005) with a presence flag. A missing bin receives zero signal and zero occupancy. Each branch uses padded Conv1d layers of widths 5, 5 and 3 with 8, 16 and 16 channels, ReLU, two max pools and six adaptive averages. The 192 joint features feed 24 units, dropout and a logit, totaling 7,713 parameters.

The V1 checkpoints used weighted binary cross entropy, AdamW and validation stopping. Seeds 7, 19, 41, 67 and 101 supply mean scores. We freeze the dual threshold at 0.45 and the forest at 0.64. Forest inputs include duration, depth, scatter, S/N, alternating depths and shape contrasts. The comparison mixes architecture and feature choice.

![Figure 4. Within-panel differences use identical resampled hosts. Repeated windows are dependent.](../figures/v2/09_paired.png)

V1 ensemble PR area was 0.86754 versus 0.86672. The paired difference of +0.00082 had a 95% interval of −0.0620 to +0.0641. Single-seed PR area averaged 0.839 ± 0.024 versus 0.861 ± 0.012 (sample SD). Fresh Q3 gave +0.076 with interval −0.038 to +0.220. New TESS gave +0.120 with interval +0.013 to +0.226. The exploratory comparisons lack multiplicity adjustment. No general ranking follows.

## Physical injection and recovery

### A paired synthetic study

Mask all usable KOI windows within one duration of center on 30 previously held-out Kepler hosts, then multiply the original PDCSAP flux by a batman transit before cleaning. The circular solar-density approximation sets a/Rs = 4.2083 P^(2/3) for P in days. Inclination satisfies cos(i) = b/(a/Rs). With k = Rp/Rs, contact duration in days is P/π times arcsin(sqrt(((1+k)²−b²)/((a/Rs)²−b²))). Use quadratic limb coefficients 0.35 and 0.25, nine subexposures over 0.020433 day, random phase and impact b uniform from 0.05 to 0.85.

Each host and period (1.7, 4.3 or 8.1 d) share geometry and noise across six depths and a control. Nominal ppm equals one million times k². The median modeled maximum at nominal 100 ppm was 113 ppm. Zero-depth folds use the 200 ppm duration. There are only 30 distinct null time series, repeated at three folding periods. The blind search sees the same null three times.

![Figure 5. Known timing yields classifier recall. Blind recovery requires both a trigger and the right period.](../figures/v2/05_recovery.png)

Across 540 injections, 316 blind and 486 known-phase trials succeeded. Null triggers were 33/90 and 19/90. At 100 ppm the rates were 13/90 and 77/90. Including 90 matched controls gives precision of 16.5% and 80.2% respectively, counting wrong-period calls against blind precision. Blind recall by increasing period was 63.9%, 57.8% and 53.9%. The model bypasses upstream instrumental processing.

## Sensitivity to weight precision

### Same weights and folded inputs

Use FP32 as reference and cast weights and inputs to FP16 on CUDA. For each convolution and dense output channel, set scale to max absolute weight divided by 127 or 7. Round to the nearest integer, clamp symmetrically, pack codes and reconstruct by multiplication before FP32 inference. Preserve biases and per-channel scales in FP32. Two four-bit codes share a byte. This measures reconstruction and storage effects. It does not test native integer kernels.

| Mode | Bytes | Relative L2 | Median ms | Weak recall | Strong recall |
|---|---|---|---|---|---|
| FP32 | 154260 | 0.00000 | 5.53 | 0.819 | 0.981 |
| FP16 | 77130 | 0.00021 | 6.68 | 0.819 | 0.981 |
| INT8 | 42240 | 0.00690 | 8.05 | 0.815 | 0.981 |
| INT4 | 23220 | 0.12740 | 6.97 | 0.785 | 0.981 |

![Figure 6. Nominal depths use area ratios. The first column is a false-positive rate.](../figures/v2/06_precision.png)

Bytes count only parameter payloads for five networks. Batch latency covers 155 test hosts on an RTX 4050 Laptop GPU, after ten warmups over 50 synchronized timings. Transfer and reconstruction are excluded. FP16 did not speed this workload. Four-bit weights reduced V1 Kepler accuracy from 83.2% to 80.6% with 97.4% agreement. On new TESS hosts, accuracy instead increased from 62.4% to 63.8%.

## Paired changes and uncertainty

### Does low precision harm weak signals more?

For each host, compute mean recall under each representation minus FP32 recall, separately for 50–200 and 500–2,000 ppm. Subtract the strong change from the weak change. Resample hosts with replacement 2,000 times, retaining all paired trials per draw. Report percentile endpoints. This conditions on the five checkpoints, selected geometries and this particular threshold. Repeated injections are not independent stars.

![Figure 7. Paired change in percentage points. A zero-width interval indicates no observed changes.](../figures/v2/07_payload.png)

INT4 lost nine decisions out of 270 weak trials, from 221 to 212. Strong decisions stayed at 265/270. The contrast was −3.33 points (95% interval −5.19 to −1.48). INT8 lost one weak decision (−0.37 points, interval −1.11 to 0). FP16 lost none. These results support a threshold-specific sensitivity to this four-bit representation. They do not establish a universal precision limit.

### Alternative explanation

INT4 also reduced control positives from 19 to 18 of 90. Mean absolute score shifts were 0.0226 on weak signals, 0.0068 on strong ones and 0.0243 on controls. Mean maximum-confidence change for weak trials was −0.0088. Strong signals approach saturation. Changes in score scale, margin or calibration could explain part of the difference. Per-seed weak recall varies widely, so a different fitted ensemble may respond differently.

## Cross-mission validation

### The historical external result did not generalize

| Panel | N | Accuracy | Precision | Recall | F1 | PR area |
|---|---|---|---|---|---|---|
| Kepler V1 | 155 | 0.832 | 0.788 | 0.940 | 0.857 | 0.868 |
| Fresh Q3 | 49 | 0.694 | 0.679 | 0.760 | 0.717 | 0.879 |
| Q3 + Q4 | 49 | 0.776 | 0.719 | 0.920 | 0.807 | 0.938 |
| Q2–4 | 49 | 0.755 | 0.697 | 0.920 | 0.793 | 0.928 |
| TESS S1 | 55 | 0.782 | 0.833 | 0.781 | 0.806 | 0.788 |
| TESS S2–9 | 149 | 0.624 | 0.608 | 0.625 | 0.616 | 0.690 |

Across new sectors, the frozen ensemble got 93/149 decisions correct (95% host interval 54.4–70.5%). Among confirmed hosts, median observed span fell from 89.25 days in historical Kepler to 24.18 days, median residual scatter rose from 247 to 347 ppm and measured median depth rose from 241 to 1,283 ppm. Among new TESS negatives the depth median was 993 ppm. Label selection and population differences confound any attribution to cadence alone.

![Figure 8. The dashed diagonal denotes agreement between mean model score and empirical label frequency.](../figures/v2/08_reliability.png)

Fit a positive temperature T on the 45 separate Kepler hosts by minimizing log loss of sigmoid(logit(mean score)/T). T = 1.0515 eased new TESS ten-bin ECE from 0.217 to 0.211 and Brier score from 0.265 to 0.263. Transform the cut with the scores to preserve the decision. This modest shift did not repair cross-mission reliability.

## Abstention and conclusions

### Ranking uncertain decisions

Binary entropy and maximum probability give the same ordering, apart from ties. Ensemble disagreement uses standard deviation across the five scores. The risk curves rank these criteria separately. The 0.80 operating rule instead uses score assigned to the predicted class because the operating boundary is 0.45. Risk equals errors divided by retained cases.

![Figure 9. TESS here means the 149 new hosts. Lines show the running outcomes among retained decisions.](../figures/v2/10_coverage.png)

On Kepler V1 the rule retained 83/155 (53.5%) at 95.2% accuracy. In Sector 1 it retained 35/55 (63.6%) at 71.4% accuracy. The new TESS panel retained 92/149 (61.7%) at 67.4% accuracy, with 21 confirmed planets among 30 retained errors. Scaling retained 90/149 (60.4%) at 67.8%. Errors on confident positives and negatives remain. Scores cannot establish planet existence.

### Limitations and future work

Requiring three complete windows selects favorable coverage. Event timing and duration can draw on much longer archive baselines. A single stellar-density assumption, approximate limb darkening, prior target selection, one fixed threshold and small host panels limit external validity. Future work should vary quantizers, use disjoint quiet stars, independently vary geometry and density, test matched false-alarm operating points and evaluate new sectors before adapting the model.

## References and provenance

### Scientific literature

G. Kovács, S. Zucker and T. Mazeh (2002). A box-fitting algorithm in the search for periodic transits. Astronomy & Astrophysics 391, 369–377. https://doi.org/10.1051/0004-6361:20020802

C. J. Shallue and A. Vanderburg (2018). Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90. The Astronomical Journal 155, 94. https://doi.org/10.3847/1538-3881/aa9e09

M. Hippke and R. Heller (2019). Transit Least Squares: Optimized transit detection algorithm to search for periodic transits of small planets. https://arxiv.org/abs/1901.02015

L. Kreidberg (2015). batman: BAsic Transit Model cAlculatioN in Python. Publications of the Astronomical Society of the Pacific. https://doi.org/10.1086/683602

C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger (2017). On Calibration of Modern Neural Networks. PMLR 70, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html

B. Jacob et al. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR. https://arxiv.org/abs/1712.05877

### Archive acknowledgements

NASA Exoplanet Archive, operated by Caltech under NASA’s Exoplanet Exploration Program. KOI table https://doi.org/10.26133/NEA4 and TOI definitions https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html

We acknowledge the NASA Kepler and TESS teams and the follow-up community. Kepler Q2–4 and TESS Sectors 1–9 products came from MAST at STScI, operated by AURA for NASA under NAS5-26555. Product URLs, release versions and SHA-256 digests are recorded under data/v2. TESS collection https://doi.org/10.17909/t9-nmc8-f686

### Disclosure

This independent student research project has no NASA affiliation or endorsement. OpenAI Codex assisted with design, programming, local execution, analysis, documentation and publication. This report has not undergone peer review. Reproducible instructions and observations are indexed at https://github.com/neurocoderai18-source/ExoHunter.
