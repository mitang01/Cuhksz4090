# Story listening · V4

V4 reads the original 50 Hz envelope and Mel files, fits forward ridge TRFs and reports **squared held-out Pearson correlation (r²)**. A single Slurm job handles the standard analysis, corrected tests, regional brain views and gain-by-lag figures.

## Run on the cluster

Unzip locally. Upload the complete **trf_v4** folder, including **brain/**, into the existing envelope_fit directory. Leave the V2 and V3 materials in place. No earlier V4, region_lags or corrected_stats package is required.

```text
/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/
    envelope_mel_features_decode/native_50hz/
    envelope_fit/
        results_v2/
            audit.status   alignment_audit.csv   pairs_used.csv   order.csv
            extract.status
            cache/HuBERT.h5
            cache/wav2vec2.h5
        trf_v4/
            run.sh
            prepare.py
            trf.py
            inference.py
            figures.py
            brain/
            README.md
        results_v4/                created by the job
```

Submit from **envelope_fit/**.

```bash
sbatch trf_v4/run.sh
```

Wait for `COMPLETE all` in trf_v4_<jobID>.out. Read the matching .err if the job fails. The job first writes the neural results, then evaluates the frozen networks and produces the complete report. It requests one CPU on gpu3node, 32 GB and 24 hours. It calls /share/home/mitan/.conda/envs/data-proc/bin/python directly. The standard run needs the existing NumPy, SciPy ≥ 1.11, pandas, h5py and Matplotlib installation. No new GPU extraction, Conda activation or Eelbrain installation is needed with the server's V2 caches.

The WAVs come from /share/workspace3/ieeg/seeg/story_listen_v2/stimuli_wav. The original raw HDF5 paths, trigger audit and electrode definitions come from the completed V2 audit. V4 rebuilds HFA from raw recordings. It uses the native NPZ paths listed in V2 order.csv and the existing V2 transformer activations. If those two activation caches are missing, restore them from the same recording and model run, or use the original V2 extraction job after a successful V2 audit. The existing neural report remains available.

### Optional modes

Only the first command above is needed for the standard analysis. Use modes individually. Do not launch overlapping jobs in the same directory.

| Command from envelope_fit | When to use it |
|---|---|
| `sbatch trf_v4/run.sh resume` | Continue from the last completed stage after an interruption. A partially completed stage runs again. |
| `sbatch trf_v4/run.sh neural` | Start fresh and stop after the neural report, including region and lag analyses. |
| `sbatch trf_v4/run.sh speech` | Fit or repeat only the network comparison after a completed neural stage, then update the report. |
| `sbatch trf_v4/run.sh figures` | Recompute inference and all available figures from the saved fits. |
| `sbatch trf_v4/run.sh boost` | Optional Eelbrain benchmark on matching outer folds. Requires Eelbrain. If it lives in another environment, set EELBRAIN_PYTHON in run.sh. |

A fresh standard or neural job resets the V4 completion flags and replaces the V4 products as it runs. Use resume only with unchanged inputs and scripts. Check completion flags before reading a report. Older optional outputs from an earlier run can remain on disk. A boost comparison belongs to the current run only when boost.status says COMPLETE. For V4 use results_v4 directly. There is no separate correction step.

## Results to inspect first

Read **results_v4/full/** first. The secondary **sensitivity/** folder excludes sub008 if that listener qualified and at least two listeners remain. This is the historical influence check identified with V3. It is a post hoc sensitivity analysis.

| Output | What it shows |
|---|---|
| Fig1_encoding | Story 01 illustration, envelope-only TRF, aligned and shifted r², M1–M4 and their incremental gains |
| group_scores.csv | Mean model r², bootstrap bounds, mean shifted r² and corrected paired test against the model's own baseline |
| group_tests.csv | Contrasts and adjusted p values. The gain_L-G row tests which rise model predicts better. |
| FigS1_checks | E alone compared with E conditional on Mel, plus filterbank and HFA sensitivity curves |
| Fig2_G_vs_L | Neural TRFs and their paired difference, network layer preferences and matched depth comparisons |
| FigS1_regions_E, FigS1_gain | Standalone envelope tracking versus shift and the incremental envelope gain over Mel, respectively |
| FigS2_regions_G_vs_L, FigS2_gains | L versus G preference and separate gains over M2 |
| Figures ending in _details | Direct differences between regions, matching listeners and held-out story families |
| Figures ending in _lags and _gain_by_lag | Regional TRFs and additive contributions to Δr², with top and side views of contributing MNI bipolar midpoints |
| trf_clusters.csv, gain_clusters.csv | Cluster mass, direction, time span, number of listeners and familywise p for each candidate |
| region_tests.csv, between_regions.csv | Within-region contrasts and direct matched regional differences |
| FigS1_boost | Optional comparison of Eelbrain boosting and ridge on matching test samples |

The root coverage.csv includes all 18 listeners, including those who do not contribute to inference. Inspect acoustic_qc.csv for exact agreement with the supplied features, preprocess_qc.csv for valid sample fractions and screen_qc.csv for selection by training fold. Keep the fold tables, shift_r2.npy and cache/ for reruns. The network tables, clip checks and leave-one-family-out influence estimates are shared between the listener cohorts.

The decoding panel remains a placeholder. Ask collaborators for aligned and shifted held-out reconstruction r² by listener and family, along with their electrode selection, envelope definition and test splits. The two illustrated Story 01 tokens at 39.21 and 90.78 seconds use an eight-band visualization. The fitted models use 32 Mel bands.

## Timing and model definitions

- V4 checks the 18-listener schedule of 250 presentations, 215 of them natural. The first DC05 rise marks speech onset. Leading silence in seconds determines WAV start. Trailing silence determines content end. The controls story17 and story18 remain in the audit only. Sub011 contributes 12 presentations including 11 natural clips from seven story families. Other listeners have 12 natural clips from eight families.
- E is the supplied envelope_log_rms and M is the supplied mel_log10_power. Both are read directly at 50 Hz. Four placeholder samples are masked. The code verifies the original 64 ms acoustic windows against the WAVs and uses their centers, 38 ms earlier than the nominal file labels. HFA is sampled at those centers. The already time-aligned network activations are interpolated to the same centers on their 50 Hz grid. This timing adjustment leaves all valid archived E and Mel values unchanged.
- There are 31 lags at 20 ms intervals from −100 through +500 ms, including zero. Positive lag means the acoustic window center precedes the target. Each clip retains its own history. The 64 ms windows, autocorrelation and forward/backward filters can spread energy across neighboring lags. Interpret negative lags cautiously.
- Mel amplitude equals ten raised to half the log10 power. G sums the band changes over two frames (40 ms) and keeps the positive part. L sums the individual positive band changes. The alternative 128-band ERB envelope is a separate sensitivity feature calculated on matching windows.
- Preprocessing uses audited bipolar pairs, saturation, flatness and outlier checks, a 1 Hz high-pass, 50/100/150 Hz notches and mean log Hilbert amplitude across eight 10 Hz subbands from 70 to 150 Hz. HFA is low-passed at 15 Hz before sampling. Artifact masks are expanded by 300 ms. V4 excludes pair-clips with less than 80% valid data. The main response uses an additional within-WAV 0.01–8 Hz bandpass. A sensitivity model uses the 15 Hz low-pass alone. Interpolation for filtering preserves the subsequent artifact masks.
- Screening uses only outer training families. It compares the maximum mean E–HFA r² across 0–400 ms against 9,999 within-clip shifts, with Benjamini–Hochberg q < .05 across pairs per listener and fold. At least five training families and six total usable families are required for a pair to be scored. Each included listener must contribute at least four scored families.
- Forward ridge regression uses training-only predictor standardization and an intercept. Leave one story family out, keeping parts of the same story together. Within each training set choose the penalty that maximizes mean inner-fold r² over 0.0001 to 1000 in powers of ten. M1–M4 share the M2-selected penalty. E-only and sensitivity models tune independently.

| Model | Inputs | Reported comparison |
|---|---|---|
| E_only | E | Aligned r² minus mean shifted r² |
| M1 | 32 Mel bands | Spectral baseline |
| M2 | M1 + E | M2 − M1 |
| M3 | M2 + G | M3 − M2 |
| M4 | M2 + L | M4 − M2 and M4 − M3 |

## Scoring and inference

All accuracy columns named r2_ contain squared held-out Pearson correlations. Each fold is squared before averaging. For network fits, each hidden dimension is centered over time and the correlation is pooled over the centered 768-dimensional arrays before squaring. The code stores no signed prediction correlations or error-based R². CSVs use fractions. Figures use percent for r² and percentage points for gains.

For each pair and held-out family, a gain is the difference between two squared scores. For example, gain_L-G = r²(M4) − r²(M3). Positive values favor L. Squaring a difference would erase this interpretation. Model accuracy is nonnegative even at chance. Fig1 E–F compare aligned r² with the mean of 1,999 individually squared shifted predictions for the same model, clip and target mask. Offsets remain at least two seconds away from correct alignment in either direction. shift_test.csv is a separate conditional timing diagnostic using synchronized draws. Its upper-tail p is excluded from figure annotations.

Temporal weights keep their signs because they are regression coefficients. The gain-by-lag curves decompose squared accuracy. If the full prediction has centered cross-product C with the target, lag t contributes C(t) × C divided by the product of the two centered sums of squares. Sum over all lags to recover r². Subtract the shifted contributions for E or the M3 contributions from M4. The code checks each sum within 1e−7 per fold and again per listener. The M4 − M3 decomposition includes shared predictor changes. Correlated lags can have canceling contributions. These are descriptive contributions to the complete score, not unique amounts explained by a lag alone.

Average pairs within listener and held-out family, then families within listener, then listeners equally. Whole-window tests use two-sided exact sign flips of paired differences with Holm correction. Separate test families cover the five primary contrasts, four models versus shift, two sensitivity contrasts, all eligible regional effects together, and all eligible matched region differences together. The 45 network L−G tests across layer and depth summaries are corrected jointly. Other network comparisons are ancillary. The eight held-out story families have overlapping training sets, so network inferences are exploratory. Unpaired absolute network scores are descriptive.

For time courses, a two-sided t threshold of p < .10 forms same-sign contiguous candidate clusters. A shared sign is applied to all observations from each listener. Enumerate all patterns up to global sign reversal and keep the maximum absolute cluster mass per pattern across both signs, lags, features and eligible regions, including pooled TRFs. Mark only clusters with familywise p < .05. Gain trajectories form a separate corrected family across both contrasts and all eligible regions before summary row selection. Optional boosting has a separate temporal sensitivity test. The procedure assumes independent listeners and joint sign symmetry under the null. With fewer than six units, the smallest attainable two-sided sign-flip p exceeds .05, so estimates remain descriptive.

Regional summary figures show only regions passing the corresponding TRF cluster test. If none qualify, they say so. All-region heatmaps and gain_by_lag.csv preserve the other estimates. Individual electrode pairs are descriptive. Brain views show actual midpoint projections, not full anatomical parcels. Bootstrap bands are pointwise 95% intervals from 10,000 resamples. Significant clusters do not establish precise onset or significance at every lag. The analysis choices follow inspection of V3 and should be described as post hoc.

The optional Eelbrain job fits E-only boosting on clean five-second blocks with four inner partitions. Paired r² comparisons use identical outer test samples and exclude folds with constant predictions. The main pipeline uses NumPy and SciPy ridge regression. The offline [Nilearn brain outlines](https://github.com/nilearn/nilearn/tree/0.12.1/nilearn/plotting/glass_brain_files) include their license in brain/LICENSE.
