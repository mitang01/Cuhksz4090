# Methods and output guide

The code implements the final group analysis. Version labels in the figures identify how each quantity was estimated. V2 supplies smooth response curves, V4 supplies prediction scores, and V5 combines these estimates and applies the group tests. The historical comparison uses the two fitted designs in this release. The alternate V3 run, canceled-amplitude models, pilot event matching, recovery simulations and optional boosting experiment are outside this analysis.

## Required data and quality checks

- The 18 study codes are listed in `config.py`. Each converted HDF5 file has root attributes `subject` and `trigger_qc_pass`. Under each recording, `segment_*` groups have `sampling_rate_hz` and `nk_start_stamp` attributes and contain `words` (samples × channels, native offset-binary signal), `channel_names`, `channel_codes` and `story_blocks`. The block fields `onset_sample` and `offset_sample` are zero-based indices within the segment. The minimum accepted sampling rate is 400 Hz.
- `event_stimuli.csv` contains `trigger_label`, `stimuli_filename` and `silence` in seconds. Pair `onset_1` through `onset_14` with the corresponding offset rows by numeric ID. The first DC05 rise anchors content onset. Subtract leading silence for the WAV start. Subtract trailing silence from the WAV end for the content end. The last fall serves as a timing check. Allow one second at each WAV edge and restrict targets to the content interval.
- `sub011` heard the first 12 presentations including one control. All other listeners heard 14. Audit all controls in position and exclude `story17` (word combinations) and `story18` (acoustic playback) from fitting. The 12 natural clips form eight story families. The three parts of `chs_story4` stay together, as do the three `szdt` parts.
- Each native and MNI TSV must contain `name`, `group`, `tissue`, `hemisphere`, `aal3`, `x`, `y` and `z`. Coordinates are in millimeters. Names and anatomical metadata must agree in both files. Match names exactly to usable channels in every segment. Retain adjacent numbered contacts on the same shaft with gray tissue, valid coordinates and a common hemisphere-specific AAL3 label. Pool hemispheres by parcel name for inference. Figures use the MNI midpoint of each bipolar pair.
- Optional CSVs live in `STORY_INPUT`. `recordings.csv` takes `subject,h5_path` and overrides the standard recording location. `channel_map.csv` takes `subject,name,code`. `exclude_contacts.csv` takes `subject,name,reason` for clinical or recording exclusions. Review unresolved contacts and apply study-specific exclusions before interpreting results. Automated artifact detection cannot determine clinical contact eligibility.

## Speech predictors

The reference archive supplies `clips.csv` with `audio,family,native_frames,duration_s,material_role,file`. Each native NPZ contains `audio`, `family`, `sampling_hz`, `time_s`, `acoustic_valid`, `envelope_log_rms` (frames × 1) and `mel_log10_power` (frames × 32). Validation uses the original mono 44.1 kHz PCM16 WAVs. The analysis reads the archived inputs at **50 Hz**, without resampling them. Their 64 ms acoustic windows are centered 38 ms before the nominal frame labels.

E is log RMS. M is the 32-band log Mel power spectrogram. For each band b compute amplitude A from its log power and take the difference from two time steps earlier.

```text
A[b,t] = 10 ** (M[b,t] / 2)
D[b,t] = A[b,t] − A[b,t−2]
G[t]   = max(0, sum_b D[b,t])
L[t]   = sum_b max(0, D[b,t])
```

The first four frames are archive placeholders. The first six frames are unusable for differences. Every lagged history stays within a single clip. Figure 1A–B illustrates two Story 01 events with eight display bands. The fitted predictors always use the archived 32-band representation.

Phone data come from `phones.npz` keyed by WAV stem or one long Praat TextGrid per natural clip with the same stem. The first two columns count phone onsets at the first grid point at or after the onset and mark occupancy of non-silent phone intervals. The reconstruction ignores empty labels, `sil`, `sp`, `spn` and `<unk>`. It writes only those two fitted columns to `basis/phones.npz`. If the historical 10 Hz decoding index exists, `basis/decoding_10hz.npz` adds aligned G and L bins and an analysis mask. Collaborator decoding results remain a placeholder in Figure 1C.

## Neural signal

At native sampling rate, subtract neighboring contacts and retain up to two seconds of continuous padding on each side. Flag rail saturation, flat contacts and extreme bipolar values or first differences using a robust cutoff of 10. Interpolate for filtering, apply a 1 Hz high-pass and notch 50, 100 and 150 Hz. Use zero-phase third-order Butterworth band-pass filters for the intervals in `config.SUBBANDS`.

Compute log Hilbert magnitude in each subband and average across subbands with equal weight. Low-pass that modulation signal at 15 Hz. Flag extreme values and extend the invalid mask by 300 ms each way. Restore missing samples and require at least 80% usable targets per clip and pair on the respective analysis grid. The response is **log amplitude in the chosen carrier band**. A low-frequency fit therefore measures variation in band amplitude, distinct from a fit to signed voltage or phase.

## Two fits

| Quantity | Basis curves (V2) | Prediction and lag gains (V4) |
|---|---|---|
| Time reference | Original frame labels | Acoustic window centers |
| Neural modulation | 15 Hz low-pass | Additional within-clip 0.01–8 Hz filter |
| Lag design | Five Gaussian basis functions, 0–400 ms | 31 lags, −100 to 500 ms |
| Training screen | Maximum absolute mean signed envelope correlation | Maximum mean squared envelope correlation |
| Ridge selection | Minimize normalized validation squared error per model | Maximize validation r², M2 penalty shared by M1–M4 |
| Main quantity | Slopes in response SD per input unit | Squared Pearson correlation in each held-out family |

Both fits use nested leave-one-story-family-out ridge regression with a training-only intercept and feature scaling. In each outer fold, scan 0–400 ms using training families only. Use 9,999 within-clip circular shifts for the screen and retain pairs with BH q < .05 within listener and fold. Require at least five usable training families and six usable families for fitting. The two screens are independent and may select different pairs or listeners. Recompute both for each neural band.

For the smooth curves fit E alone and separate B + G and B + L models. B includes E, summed Mel amplitude, phone onsets, phone occupancy, M and spectral flux. The basis model score 1 − SSE/SST appears in the historical comparison. Slope shapes and scales describe these fits. Use the held-out prediction contrasts below for the feature comparison.

| Prediction model | Features | Comparison |
|---|---|---|
| E only | E | Aligned r² minus mean shifted r² |
| M1 | M | Spectrogram baseline |
| M2 | M + E | M2 − M1 measures E gain |
| M3 | M + E + G | M3 − M2 measures G gain |
| M4 | M + E + L | M4 − M2 measures L gain |

**M4 − M3** is the paired preference. Positive values favor L and negative values favor G. Squaring occurs before averaging. Each neural model uses 1,999 within-clip shifts to estimate its chance baseline. The lag contributions add back to the whole-window r² contrast, checked in every fold. The two sets of time axes differ by 38 ms in their reference points and also differ in the fitted models.

## Speech encoders

The two base encoders each supply 12 transformer layers with 768 units. Use the original 16 kHz waveform processing, with waveform normalization for HuBERT. Extract activations from 16-second target chunks with up to two seconds of context on either side. Align by receptive-field center and interpolate activations onto the required time grid. The network score pools centered cross-products and energies over units. Networks are fitted once to the stimuli, independently of neural recordings.

The reuse mode checks stage completion, the native-50-Hz V4 version, the clip schedule and natural-story silence values, both model names, 12 layers and eight families. It reads the past-context V2 and V4 network scores, plus optional V4 clip diagnostics. Reuse assumes the same audio, features, annotations and pretrained models. It imports no neural samples, electrodes, selected pairs or neural fits.

## Inference

- Average pairs within each listener and held-out family, then average families within each listener. Require four scored families per listener for the pooled fits. The basis curves also require four within each reported region. Prediction summaries use available regional data from eligible listeners. Direct region contrasts match the same listener and family. Pair-level marks and anatomical points are descriptive.
- Two-sided sign-flip tests require at least six independent units. Keep listener signs synchronized across times and regions. Exact enumeration uses global sign symmetry. Inference assumes sign symmetry under the null. Intervals are pointwise 95% bootstrap intervals.
- Holm adjustment covers the five group contrasts together and model-versus-shift tests separately. Within-region tests and between-region tests each have their own complete family. Report both Holm p and exploratory Benjamini–Hochberg q. The latter targets FDR under appropriate dependence assumptions. The analytical choices followed inspection of earlier results.
- Temporal tests use contiguous same-sign clusters with two-sided forming threshold .10 and maximum absolute cluster mass at familywise p < .05. Separate maxima cover the smooth TRFs, the standardized prediction filters and the two regional lag-gain contrasts. A cluster bar supports a cluster-level result. It does not establish pointwise significance or exact latency.
- Network inference uses story families as units, synchronizing signs across layers and models. A joint maximum absolute t covers 48 layer, depth-block and early-minus-late comparisons. Overlapping training sets make this exploratory.
- All corrections apply within the analyzed neural band and cohort. The workflow does not test a difference between bands. A significant result in one band and a nonsignificant result in another cannot establish that difference.

## Result guide

Each band has `basis/` and `prediction/` for inputs, audits, screening, fitted folds and intermediate tables. `report/` contains the group results, with `full/` for eligible listeners and `sensitivity/` for the historical post hoc check excluding `sub008` when that listener contributes to prediction and at least two remain. `cohorts.csv` lists prediction coverage. `basis_listeners.csv` records eligibility for the smooth fits. If fewer than two listeners qualify for prediction, the run retains coverage, network results and available basis estimates and skips unsupported group prediction plots.

| Output in a report cohort | Interpretation |
|---|---|
| `Fig1_encoding`, `Fig2_G_vs_L` | Stimulus example, response curves, prediction gains and network readouts |
| `Regional_TRFs`, `FigS1_checks` | Regional smooth curves and prediction-filter sensitivity checks |
| `FigS1_regions_E`, `FigS1_gain` | Tracking versus shifted predictions and incremental gain beyond Mel |
| `FigS2_regions_G_vs_L`, `FigS2_gains` | Paired preference and separate feature gains |
| `*_details` | Matched comparisons between regions |
| `*_lags` | Standardized weights in regions with corrected weight clusters |
| `*_gain_by_lag` | Additive contributions in regions passing the exploratory whole-window BH criterion |
| `group_tests.csv`, `group_scores.csv` | Group contrasts and absolute prediction |
| `region_tests.csv`, `between_regions.csv` | Regional effects and matched regional differences |
| `filters.csv`, `trf_clusters.csv` | Smooth slopes and cluster tests |
| `gain_by_lag.csv`, `gain_clusters.csv` | Prediction decomposition and corresponding cluster tests |

Figures use percentages for r² and percentage points for gains. CSVs use fractions unless a column explicitly specifies percentage points. `report/Version_comparison` and `report/version_comparison.csv` compare the V2 and V4 fits descriptively. The two schematic projections show MNI midpoints. Sagittal views superimpose both hemispheres.
