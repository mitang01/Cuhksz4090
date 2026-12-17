# Four-model TRF analysis · V3

This update uses the completed V2 run. Keep your current scripts and the entire server copy of `results_v2/`, including `cache/`. V3 writes separately to `results_v3/`. No package installation or new GPU extraction is required with those caches.

## Install and submit

Unzip locally. Upload the **trf_v3 folder** to the existing directory on the cluster. Check that the layout is exactly one folder deep.

```text
/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/
    results_v2/
        cache/
        order.csv
        screen_qc.csv
        ...
    trf_v3/
        01_neural.sh
        02_speech.sh
        03_figures.sh
        run.sh
        trf.py
        neural.py
        speech.py
        stats_tables.py
        figures.py
        README.md
```

From `envelope_fit/` submit these jobs individually. Use the paths shown, since the older jobs in the parent folder have different purposes.

```bash
sbatch trf_v3/01_neural.sh
```

Wait for `COMPLETE neural` at the end of the matching `trf3_neural_<jobID>.out`.

```bash
sbatch trf_v3/02_speech.sh
```

Wait for `COMPLETE speech` in `trf3_speech_<jobID>.out`.

```bash
sbatch trf_v3/03_figures.sh
```

Wait for `COMPLETE figures` in `trf3_figures_<jobID>.out`. Review the matching .err file if any job fails. The job ID alone only confirms submission. Run just 03 for subsequent redraws from completed V3 fits. Repeating a stage overwrites its V3 outputs. Read figures only after the current run completes.

All three jobs use one CPU core on gpu3node and invoke `/share/home/mitan/.conda/envs/data-proc/bin/python` directly. No activation line is needed. The memory and time requests are 24 GB / 24 h, 24 GB / 12 h and 12 GB / 1 h respectively. If you customized your old CPU partition or account, copy those scheduler settings to the three new wrappers. Do not add a GPU request for these CPU fits.

### Missing caches

The downloaded CSV and figure folder alone cannot support the refit. The server must still contain the following V2 products.

* Completed audit and neural stages, order, alignment, pair and screening tables, per-clip acoustic NPZs, and per-listener HFA NPZs. The original story01.wav is read for the illustration.
* Completed extraction and both `results_v2/cache/HuBERT.h5` and `results_v2/cache/wav2vec2.h5`.
* Retain `results_v2/cache/cv.csv` or `listener_families.csv` to verify the old outlier. Retain `results_v2/layer_scores.csv` for the old CI check.

If these are missing, first restore the original V2 run from backup if available. Otherwise preserve any old results you need before rebuilding. The original parent-folder `sbatch 01_audit.sh` followed by `sbatch 02_neural.sh` can regenerate the V2 acoustic and HFA caches. If the only missing files are the network activations, run the original `sbatch 03_extract_gpu.sh` with one GPU after a successful V2 audit. The old job 04 is only necessary to restore the historical layer-score comparison. Never combine data from different clocks, recordings, electrode overrides or checkpoints. V3 checks the tag files, folded pair identities, story timing, screen decisions, available HFA rows and activation shapes.

## Model specification

The same ridge TRF implementation fits every neural pair and every layer of each frozen speech model. It uses NumPy and SciPy. Each scalar has 21 freely fitted weights at 0, 20, …, 400 ms. Positive lags mean the acoustic feature precedes the target. All four models receive the same valid rows and story-family folds.

| Model | Inputs | Lagged columns, excluding intercept |
|---|---|---:|
| M1 | 32 log10 Mel power bands | 672 |
| M2 | M1 + original broadband log RMS envelope E | 693 |
| M3 | M2 + global amplitude rise G | 714 |
| M4 | M2 + sum of within-band amplitude rises L | 714 |

Convert each log10 Mel power to amplitude with 10 raised to half that power. Subtract the amplitude 40 ms earlier within the clip. G sums changes across bands and retains the positive part. L retains positive changes in each band and then sums them. M3 and M4 are competing branches. There is no C fit. V2's phone, flux, pooled-amplitude and other controls appear only in the historical diagnostic.

For E, G, L and L−G the four signed differences in held-out R² are M2−M1, M3−M2, M4−M2 and M4−M3. Positive M4−M3 favors L. The last contrast asks which branch predicts better. A positive difference between two negative scores still leaves both below the held-out mean reference.

### Fitting and score interpretation

* V2 supplies the bipolar reference, artifact handling, 70–150 Hz HFA, WAV timing, analysis masks and envelope screening at training-fold q < .05. Reusing these keeps the same recording and eligibility criteria for this refit. Only natural stories enter. Sub011 heard 12 presentations including one control, hence at most 11 natural clips from seven families. Other subjects have 12 natural clips from eight families. Related parts always stay together.
* In every outer training set choose one ridge penalty from 0.0001 through 100 in powers of ten. Minimize average inner held-out family loss divided by family target sum of squares using only M2. Refit M1–M4 with this same penalty. Each stage uses its own training mean and SD, a free intercept, and the objective mean squared loss plus alpha times squared standardized-predictor weights. The shared reference penalty keeps regularization matched. It need not optimize each branch separately.
* Test R² is one minus prediction SSE divided by the sum of squared deviations about each held-out family's target mean. Multiple network units contribute their sums of squares jointly after separate unit mean removal for the denominator. R² remains signed. Scores are fractions in CSVs and percentages or percentage points on plots. Each neural pair also has an independently tuned E-only benchmark for comparison with earlier work. It is outside the four-model hierarchy.
* The r_ columns give held-out prediction correlation for neural fits and the normalized inner product of time-centered prediction and target matrices for network fits. offset_ is the fraction of target variance spent on the mean prediction error, equal to the squared difference of means times the number of frames divided by target sum of squares. Adding it to raw R² diagnoses the score after centering predictions and targets within each held-out family. This uses test means for diagnosis only. A high correlation with negative raw R² can reflect a mean shift or gain error.
* The neural TRFs are the E weights from M2, G weights from M3 and L weights from M4 in training target SD per training predictor SD. L−G compares paired standardized slopes at the same lag. The filters come from different models. Their difference and the predictive score difference answer different questions. Filter tests are descriptive, conditional on envelope-responsive electrode selection and the overlapping training data.

## Inference and figures

Read `results_v3/full/` first. Eligible listeners contribute at least four scored families overall. Average electrodes within each listener and family, then families within listener, then listeners equally. In regional analyses include every observed region in those listeners. Use all available scored families in that region, even if only one. This deliberately relaxes V2's regional coverage rule. For regional differences first match listener and exact held-out family, average electrodes within each side, subtract, then average the differences within each listener. A listener with no shared family for that comparison contributes nothing.

Raw, two-sided exact sign flips test zero under sign symmetry using one sign per listener. One listener gives a descriptive estimate only. With five listeners the smallest possible two-sided p is .0625. With six it is .03125. For figures, * means raw p < .05, ** < .01 and *** < .001. A dagger identifies .05 ≤ p < .10 as an exploratory flag. Long TRF ticks mark p < .05, shorter ticks the exploratory band. Unmarked effects and effects without statistical support remain visible. Pointwise 95% intervals use 10,000 bootstrap resamples. The q column gives Benjamini–Hochberg adjustment across valid tests in each table, separately by cohort. Figures use unadjusted p, including pointwise lag tests. These comparisons are exploratory after reviewing V2.

| Output in each cohort folder | Interpretation |
|---|---|
| Fig1_encoding | Real Story 01 audio example, decoding placeholder, E TRF, held-out model fits and incremental gains |
| Fig2_G_vs_L | Neural TRFs, direct paired weight contrast, layer-by-layer signed network bars, four-layer averages and paired architecture differences |
| FigS1_regions_E | MNI projections, E gains for bipolar pairs, regional listener tests and E weights over time |
| FigS2_regions_G_vs_L | Corresponding M4−M3 gains and L−G weights |
| FigS2_gains | M3−M2 and M4−M2 distributions on a common horizontal scale |
| FigS1 and FigS2 files ending in _details | Direct regional differences, with signed color, number of shared listeners and significance marks |
| group_tests.csv, listener_scores.csv, listener_families.csv | Absolute performance, incremental contrasts, diagnostic r and underlying estimates |
| filters.csv, region_filters.csv | Standardized group and regional temporal filters with pointwise tests |
| region_tests.csv, between_regions.csv | Within-region estimates and matched region A minus region B effects, including raw p and q |
| electrodes.csv | Every contributing bipolar pair with MNI coordinates, held-out family count, effect and exploratory flags |

Rainclouds show observations, a median and quartiles with 1.5-IQR whiskers, plus a smoothed half violin when at least two distinct values exist. Density tails may extend past the extreme observations. Regional rainclouds show pairs, so their visible centers can differ from equal-listener estimates. Regional stars use listeners. Dark outlines identify individual pairs with raw p < .05 by sign flips across their held-out family scores. These pair flags are exploratory consistency checks. Overlapping fits and fold-dependent selection limit their calibration. They cannot establish a group effect or an independent electrode sample size. A significant effect in one area alone does not establish an area difference. Use the matched tables for that claim.

### Sensitivity and audit files

* `v2_influence.csv` checks the previously plotted +4.493592 percentage-point gain in V2 Fig. 1g against the original fold scores, 16-listener count and group mean. Only a unique match triggers the separate `sensitivity/` results, omitting that listener across all neural measures and regions. The folder title identifies the omitted listener. This is a post hoc sensitivity check. The full cohort and every story family remain available. If no match is verified, consult the table and the job log. Ignore any stale sensitivity folder from an earlier run.
* `pair_folds.csv` and `pair_filters.csv` contain raw V3 pair-by-family results, including the selected common penalty in the first file. Retain these for redraws. No participant plots are generated.
* `hubert_v2_replay.csv` reproduces the old HuBERT layers 1–2 on szdt with the V2 lag basis and controls. Check matches_saved first. The mismatched column uses alpha .01 for G and .001 for L. matched_weak sets both to .001 and matched_strong sets both to .01. The original difference equals matched_strong plus penalty_component. The latter measures the change from altering only L's penalty.
* `hubert_v2_intervals.csv` compares the historical bootstrap widths when swapping only that one family result, keeping the seven other scores intact. Rows appear only when the old scores match the cached activations. These comparisons diagnose the original anomaly. The new fits use all eight families with the shared M2-selected penalty. No clipping, family deletion or forced narrowing is applied.
* `layer_scores.csv`, `layer_summary.csv` and `depth_tests.csv` cover both speech networks and all four model scores and gains. Each depth is an average within a family over layers 1–4, 5–8 or 9–12. Paired network differences are HuBERT minus wav2vec2 on the same families. Inference is exploratory over eight held-out families with overlapping training folds. `network_clip_qc.csv` breaks each test family into clips. `network_influence.csv` reports how mean L−G changes if one family score is omitted without refitting. These estimates stay identical in the two listener cohorts.
* `illustration.csv` contains the two tā transitions at 39.21 and 90.78 s. The figure reproduces the eight-band STFT illustration with 40 ms Hann windows and a 10 ms step. It has a separate acoustic definition from the fitted 32-band features. The envelope decoding placeholder awaits neural-only E reconstruction and shifted-null R² by listener and held-out family.
