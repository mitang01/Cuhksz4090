# Group analysis of speech envelope tracking · version 2

## Upload and run

Unzip locally. Upload the **contents** of the ZIP directly to `/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/`. Keep `phones.npz` next to `design.py`. Replace the earlier script versions together. Back up any personal changes first. The jobs read the raw inputs and write into `envelope_fit/results_v2/`. Slurm writes logs beside the scripts. Repeating a job replaces its generated files.

From the upload directory, submit **one job at a time**. Each submission returns a job ID. Wait for the matching `env_<stage>_<jobID>.out` to end with `COMPLETE <stage>` before continuing. A submitted job ID alone does not establish success. Check the matching `.err` if the completion line is missing. Use the explicit filenames below. A wildcard would pass the other filenames as arguments to a single job.

**1. Check the inputs and generate acoustic features.**

```bash
sbatch 01_audit.sh
```

Wait for `COMPLETE audit`. Review the audit checklist below before job 02.

**2. Run preprocessing, envelope screening, encoding, group inference and the first set of figures.**

```bash
sbatch 02_neural.sh
```

Wait for `COMPLETE neural`. The main and follow-up neural analyses are now finished. Speech network panels will fill in after job 04.

**3. Extract speech network activations on one GPU.**

```bash
sbatch 03_extract_gpu.sh
```

Wait for `COMPLETE extract`. This job runs both frozen checkpoints one at a time.

**4. Fit the speech model readouts on CPU, calculate depth tests and redraw the figures.**

```bash
sbatch 04_models_cpu.sh
```

Wait for `COMPLETE probe`. This completes the main workflow. The three decoding panels remain reserved for the decoding team.

**5. Optional sensitivity analysis.** Run once after job 02 if you want to assess whether the design can distinguish the two computations in simulation.

```bash
sbatch 05_recovery.sh
```

The only analysis output is `conditional_recovery.csv`. The job fits simulated outcomes using the observed masks, selected pairs and penalty choices. It leaves the real-data fits and figures alone. It does not fit C. Job 02 already did that.

**6. Optional redraw.** Use after job 02 or 04 to rebuild statistics and artwork from saved scores and filters.

```bash
sbatch 06_redraw.sh
```

This reads the completed neural results and any completed network scores. It skips preprocessing, model fitting and GPU extraction. It cannot incorporate changes to the data, timing or eligibility criteria. Keep the entire `results_v2/cache/` folder and the `.status` files.

### Cluster settings

The numbered scripts set the working directory and call the internal `run.sh` on the allocated node. They use `/share/home/mitan/.conda/envs/data-proc/bin/python` directly, with one BLAS thread. The requirements files are for reference. The jobs install nothing and load both checkpoints offline. The optional `make_phones.py` rebuilds the supplied phone archive from the original Mac files and is never run on the cluster.

| Job | CPU cores | Host RAM | Time limit | GPUs | Stage in log |
|---|---:|---:|---:|---:|---|
| 01_audit.sh | 1 | 8 GB | 1 h | 0 | audit |
| 02_neural.sh | 1 | 32 GB | 24 h | 0 | neural |
| 03_extract_gpu.sh | 1 | 24 GB | 4 h | 1 | extract |
| 04_models_cpu.sh | 1 | 24 GB | 12 h | 0 | probe |
| 05_recovery.sh | 1 | 16 GB | 12 h | 0 | recovery |
| 06_redraw.sh | 1 | 8 GB | 1 h | 0 | redraw |

These are initial requests. All scripts use the supplied example partition `gpu3node`. If the cluster assigns CPU-only jobs to another partition, edit the partition in 01, 02, 04, 05 and 06 before uploading. Only 03 pins `gpu05` and requests `#SBATCH --gres=gpu:1`. Adjust that pin if the scheduler assigns GPU nodes automatically. Allow at least 10 GB of free working space. The two activation files together use about 5.8 GB, and rerunning extraction requires additional temporary space.

## Audit checklist

1. Check `results_v2/audit_summary.csv` for all 18 listeners, zero alignment flags and plausible pair counts. Review any unresolved contacts or listeners with zero pairs. A completed audit can still contain excluded channels.
2. Inspect `alignment_audit.csv` for **250 rows** (12 for sub011 and 14 for each of the other 17 listeners), the HDF5 paths actually chosen, the TSV locations, order and plausible times. Verify that all recovered recordings are the intended versions. `stimuli.csv` compares the CSV silence with the first annotated phone as a coarse check. TextGrid times are rounded to the 20 ms grid.
3. Inspect `channel_issues.csv` together with `channels.csv` and `contacts.csv`. In the local sub023 header, C3, C4, F3 and F4 each occur twice. Verify the correct depth input from recording documentation before supplying an override. Unresolved labels are automatically excluded. Names are case sensitive, so C3 and c3 remain distinct.
4. Review `pairs.csv`, `pairs_used.csv` and `anatomical_coverage.pdf`. The first table records adjacent candidates, exclusion reasons, both endpoint labels, NK codes and midpoint coordinates in both spaces. The second contains only eligible pairs and a zero-based index per listener. These are generated reports. The earlier manually edited `pairs.csv` is ignored. Transfer any clinically determined exclusions into the file below.
5. If you change any input or override, submit job 01 again and review the revised audit. Then repeat the affected fitting jobs. Re-run 03 and 04 if the WAVs, checkpoint or acoustic timing changed. Avoid concurrent writes to the same run directory.

### Optional corrections before job 02

Place any of the following UTF-8 CSV files **beside the scripts**. Omit files you do not need. Use exact identifiers such as `sub023`. The audit checks mappings against each segment.

| File | Exact header | Use |
|---|---|---|
| `recordings.csv` | `subject,h5_path` | Point an individual participant to an alternate recovered HDF5 file using its absolute path. |
| `channel_map.csv` | `subject,name,code` | Assign a verified NK `channel_codes` value to an anatomical contact. The code differs from the HDF5 column index. |
| `exclude_contacts.csv` | `subject,name,reason` | Exclude known bad, seizure-onset or otherwise unsuitable contacts and all pairs touching them. |

No automated procedure identifies pathological contacts. Apply your clinical team's exclusions. The automatic artifact rules handle transient recording quality only.

### Input layout and clocks

The default data root is `/share/workspace3/ieeg/seeg/story_listen_v2/`. A typical subject directory contains these files.

```text
sub023/
    nk_story.h5
    sub-023_electrodes.tsv
    sub-023_space-MNI152NLin2009cAsym_electrodes.tsv
```

The default HDF5 takes priority. If absent, the pipeline looks in `/share/home/mitan/story_listen_v2_review/sub023/`. An explicit `recordings.csv` path takes precedence over both. The two TSVs are read from the HDF5 directory or the standard subject directory. The data root also contains `event_stimuli.csv` and `stimuli_wav/`. Features are in `/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_mel_features_decode/`.

The cohort consists of sub001, sub002, sub004, sub005, sub007, sub008, sub009, sub010, sub011, sub012, sub013, sub014, sub017, sub018, sub019, sub020, sub021 and sub023. Each HDF5 must pass the converter's trigger QC. Only sub011 has 12 blocks, corresponding to the first 12 positions in the complete 14-row event table. All other listeners require 14 blocks. Segments are ordered by acquisition timestamp. The numeric suffix of `trigger_label` determines file order. Story17 and story18 keep their trigger positions. The full design contains 12 natural clips grouped into eight story families. Parts of a story always stay together. Screening, encoding and recovery for sub011 use only natural clips among the first 12 presentations. For decoding, use `alignment_audit.csv` to apply the same restriction to sub011. Keep the full stimulus table for the other listeners and speech models.

The first DC05 rise marks **actual speech onset**. For a feature at WAV time t, neural time in seconds is `onset_sample / sampling_rate_hz − silence + t`. The embedded silence is already in seconds. For a rise at 12.40 s and silence of 0.35 s, the WAV starts at 12.05 s and its 0.35 s feature aligns to 12.40 s. The last fall is a QC reference. WAV end minus last fall outside −0.5 to +5 s, overlapping blocks or incomplete recording support stop the audit. There is no fitted latency or drift correction.

## What is being tested

For each of 32 bands, take amplitude as 10 raised to half the stored log10 Mel power. Let d denote the change over the preceding 40 ms. Features are computed at 50 Hz before binning for decoding.

| Quantity | Computation | Question |
|---|---|---|
| G | max(0, sum of d) | Is a rise computed after pooling bands? |
| L | sum of max(0, d) across bands | Are positive changes computed in each band before pooling? |

**Primary test in Figure 2.** Compare the two equally sized models on identical held-out samples. The contrast is R²(B + L) − R²(B + G). A positive difference favors frequency-specific rises and a negative difference favors global rise. Interpret the direction together with the interval, sign-flip test and gains over B. A nonsignificant contrast leaves the comparison unresolved.

B contains original log RMS E, summed Mel amplitude, phone onsets, speech occupancy, 32 log-Mel levels and Euclidean flux. Extended controls add positive changes in E, normalized spectral flux, a pitch proxy, voicing, pause starts, inter-onset intervals and broad phone classes. The free model allows 32 independent rise filters.

**Follow-up in Figure 3.** C = L − G measures how much positive change disappears when simultaneous falls offset rises across bands. For +4 and −3 the two hypotheses give 1 and 4, and the offset portion is 3. The follow-up asks whether a separate filter for this component improves prediction once G and the controls are included. Its contrast is R²(B + G + C) − R²(B + G). G and C can have different weights in the joint fit. Because L = G + C, the constrained L model gives both the same temporal filter. A gain for C alone cannot decide the primary comparison. The matched-event analysis compares the normalized G-minus-L squared error reduction at high and low C, from 40 to 200 ms after the later feature timestamp. The 108 pilot transition pairs were matched by broad phonetic class and acoustic similarity. Both windows must be usable.

### Preprocessing and responsive contacts

* Join the native and MNI tables by exact name and verify matching shaft, tissue, hemisphere and AAL3 labels. Match recorded channels by name and unique NK code across segments. Use adjacent numeric contacts from one shaft. Both must be gray matter in the same hemisphere-specific AAL3 parcel with valid coordinates. Treat the arithmetic midpoint as the pair location. Pool left and right homologues for regional tests after checking both endpoints. This conservative choice excludes boundaries, white matter and missing labels.
* Convert offset-binary words to floats, center at 32768 and subtract adjacent contacts. Equal contact gains and 50 Hz mains are assumed. Flag clipping, flat signals and robust outliers in voltage and its derivative. Interpolate for filtering only. With up to two seconds of padding, use zero-phase 1 Hz high-pass, 50/100/150 Hz notches and eight 10 Hz Hilbert bands spanning 70–150 Hz. Average log analytic amplitudes, low-pass at 15 Hz and sample at the 50 Hz feature times. Mask high-frequency activity (HFA) outliers and artifacts with a 300 ms margin. Drop clips for a pair when less than 80% is usable. See `preprocess_qc.csv`. The high-gamma approach draws on [Akbari et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6351601/) with study-specific settings.
* In each held-out family fold, use training stories alone to screen for the maximum absolute E–HFA correlation at lags 0–400 ms. Use 9,999 clip-wise circular shifts with the same lag search and Benjamini–Hochberg correction over pairs within each listener and fold. Require q < .05, at least five valid training families and a usable test family. This establishes operational responsiveness to E. Other covarying speech features may also contribute.
* Fit ridge models with a free intercept, training-only scaling and inner leave-one-family-out penalty selection. Trim one second at each clip boundary and use five Gaussian lag functions centered at 40, 120, 200, 280 and 360 ms. Each model uses the same clean rows. Test R² can be negative. Lags refer to feature timestamps. Offline filtering limits precise latency interpretation.

### Group inference and outputs

Pair and fold records are technical intermediates. All neural inference is at group level. Average matched scores over responsive pairs within listener and held-out family, then across families within listener. Require at least four scored families. Give each contributing listener equal weight. Report two-sided exact sign flips under independent, symmetric listener effects conditional on these stories. The primary comparison has a single prespecified test. Holm adjustment covers secondary scalar comparisons. Bootstrap intervals are pointwise 95% intervals. Filter marks use a synchronized maximum across 21 lags and five curves, including the joint C minus joint G contrast.

| Output in `results_v2/` | What to read |
|---|---|
| `Fig1_encoding` | Envelope tracking and representation tests. M1 is E, M2 is G, M3 is the 32 band levels, M4 is the 32 rises, M5 combines levels and rises. |
| `Fig2_G_vs_L` | Primary neural comparison, sensitivity to controls, filters from separate fits and speech network comparison. |
| `Fig3_C_followup` | Incremental C gain, C filter, matched events and the network follow-up. |
| `FigS1_regions_E`, `FigS2_regions_G_vs_L`, `FigS3_regions_C` | MNI projections and regional estimates. Matching `_details` files give lag maps and directly paired regional differences. |
| `group_tests.csv`, `group_scores.csv`, `filters.csv` | The primary result is row `L-G` of `group_tests.csv`. Follow-up row `C gain` gives the conditional result. Table values are fractions. Some axes scale by 100 to display percentage points. |
| `coverage.csv`, `pair_coverage.csv`, `screen_qc.csv` | Numbers screened, responsive and used. A pair may qualify in some folds only. |
| `region_scores.csv`, `region_tests.csv`, `region_filters.csv`, `between_regions.csv` | Regional scores, within-region tests, corrected filters and differences using shared listeners and families. |
| `family_scores.csv`, `omit_family_scores.csv` | Sensitivity to dropping one family's held-out scores. This diagnostic does not retrain the models. |

Figures are saved as PDF and 600 dpi PNG. The regional analysis covers every eligible AAL3 region. Require six contributing listeners for inference and six shared listeners for a paired comparison, each with at least four common families. Regions below threshold retain descriptive estimates where available. Empty P and q values mean untested. Apply Benjamini–Hochberg adjustment across E, the primary contrast and C gain within the set of region tests, and separately across all paired region contrasts. Regional filter tests also use Bonferroni correction over tested regions. Spatial rings identify a significant group region. They make no claim about specific electrodes.

### Speech models and recovery

Load `chinese-hubert-base` and `chinese-wav2vec2-base` from `/share/home/mitan/models/`. The script uses the expected 16 kHz waveform settings for [HuBERT](https://huggingface.co/TencentGameMate/chinese-hubert-base/blob/main/preprocessor_config.json) and [wav2vec 2.0](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base/blob/main/preprocessor_config.json), checks local processor metadata when present, and records checkpoint hashes. It interpolates each layer to the stimulus grid using convolutional frame centers, with 16 s chunks and up to 2 s of surrounding context. Ridge models predict all 768 units per layer. The default lag range is 0–400 ms, with a separate ±400 ms sensitivity analysis. The networks have bidirectional context.

Inspect `layer_scores.csv`, `layer_summary.csv` and `depth_tests.csv`. Network plots summarize the eight held-out families for fixed weights. Depth bins cover layers 1–4, 5–8 and 9–12. Exploratory sign flips use a synchronized maximum over 18 contrasts per context, including paired HuBERT minus wav2vec 2.0 differences. Overlapping training folds limit generalization. Layers and units do not count as independent listeners.

Job 05 uses 200 realizations of shifted HFA, with noise, E alone or additional G, L, mixed or flux components at a 120 ms basis center. The output reports the fractions favoring G and L under each simulation. These diagnose conditional discriminability and directional bias. They are neither inferential P values nor prospective power estimates.

## Decoding handoff

Send `results_v2/decoding_10hz.npz` to the decoding team after 01. It preserves the original 15,632 rows, masks, time bins and row identifiers. It adds G, L and C averaged over five native 50 Hz frames. Use the same eligible listeners, story-family splits and matched clean test rows. Keep historical cohorts separate.

| Reserved panel | Requested estimate |
|---|---|
| Figure 1c | Neural-only E reconstruction, test R² versus a within-clip shift null |
| Figure 3g | Neural-only C reconstruction with the same type of null |
| Figure 3h | Incremental C test R² from adding neural features to acoustic controls |

For Figure 3h, fit acoustic-only and acoustic-plus-neural models on matched folds. Suggested controls are E, G, positive E change, summed Mel amplitude, Euclidean flux and 32 log-Mel levels. Omit L because L and G together determine C exactly. Tune penalties inside the training data. Request one row per listener and held-out family with these fields plus the shift replicates or details of their generation.

```text
subject,family,n_test,r2_E,r2_E_null,r2_C,r2_C_null,r2_C_acoustics,r2_C_acoustics_neural
```

The intended panels show listener points, group means, 95% intervals and Holm-adjusted tests across the three decoding estimates. The present scripts leave labeled placeholders until the decoding results and their format are available.
