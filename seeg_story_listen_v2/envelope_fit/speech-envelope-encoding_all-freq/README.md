# SEEG envelope encoding from delta through gamma

This is the private Slurm deployment. It includes the same analysis modules, tests and brain assets as the high-gamma repository. The band settings and launch paths are different. Keep this folder off the public repository because it includes account-specific cluster paths.

## Submit

1. Upload this **entire folder** under `/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/`. Leave the existing scripts, `phones.npz` and results directories in place.
2. From `envelope_fit/`, submit the array with one command.

```bash
sbatch speech-envelope-encoding_all-freq/scripts/run.sh
```

Each task runs the audit, validates the existing speech-model scores, filters the native recordings, repeats both training-only screens, refits both designs and produces corrected group tables and figures. No separate high-gamma job, GPU allocation, Conda activation or package installation is needed. The script calls `/share/home/mitan/.conda/envs/data-proc/bin/python` directly.

| Array task | Output folder | Carrier range | Subbands for log amplitude |
|---|---|---|---|
| 0 | `delta` | 1–4 Hz | 1–4 |
| 1 | `theta` | 4–8 Hz | 4–8 |
| 2 | `alpha` | 8–13 Hz | 8–13 |
| 3 | `beta` | 13–30 Hz | 13–30 |
| 4 | `gamma` | 30–70 Hz | 30–40, 40–50, 50–60, 60–70 |

The lower delta edge follows the existing 1 Hz high-pass. Gamma stops at the lower edge of the completed 70–150 Hz analysis. Filter edges are nominal cutoffs. All bands use log Hilbert magnitude, with equal averaging across gamma subbands. The original 50 Hz line notch remains active inside gamma. The acoustic inputs remain at 50 samples per second.

The array requests one CPU, 32 GB and 24 hours **per band** on `gpu3node`. At most two tasks run concurrently. Slurm writes `story_bands_<arrayID>_<taskID>.out` and `.err` under `envelope_fit/`. Look for `COMPLETE <band>` in the output and `COMPLETE` in the band’s `report.status`.

## Run part of the workflow

These commands are alternatives to the full submission. Allow earlier jobs for the same band to finish first.

```bash
# Optional first check of the inputs and saved speech-model scores
sbatch --array=0 speech-envelope-encoding_all-freq/scripts/run.sh audit

# Submit or resume only theta
sbatch --array=1 speech-envelope-encoding_all-freq/scripts/run.sh

# Resume only alpha and gamma
sbatch --array=2,4 speech-envelope-encoding_all-freq/scripts/run.sh

# Redraw all bands from completed statistics
sbatch speech-envelope-encoding_all-freq/scripts/run.sh figures
```

Running the original full command again reuses completed stages and restarts any interrupted stage from its beginning. A lock prevents simultaneous writers for the same band. Every task records its settings, software versions and selected checksums in `manifest.json`. If you change inputs, exclusions or code, start a fresh output root, for example with the following command.

```bash
sbatch --export=ALL,STORY_OUTPUT=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/results_all_freq_r2 speech-envelope-encoding_all-freq/scripts/run.sh
```

## Existing cluster inputs

| Input | Location |
|---|---|
| Recordings, TSVs, `event_stimuli.csv` and `stimuli_wav/` | `/share/workspace3/ieeg/seeg/story_listen_v2/` |
| Fallback recording directory | `/share/home/mitan/story_listen_v2_review/` |
| Original colleague-supplied feature package | `/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_mel_features_decode/` |
| Phone inputs and optional `recordings.csv`, `channel_map.csv` and `exclude_contacts.csv` | `envelope_fit/` |
| Basis network results | `envelope_fit/results_v2/order.csv`, `probe.status` and `layer_scores.csv` |
| Prediction network results | `envelope_fit/results_v4/pipeline.version`, `speech.status` and `layer_scores.csv`, plus `network_clip_qc.csv` if present |

Use the original `phones.npz` in `envelope_fit/` or supply the natural-story TextGrids in `envelope_fit/annotations/`. The two model readouts depend on the audio and predictors, so the network panels should repeat across bands. The launcher checks the schedule, model names, fold coverage and status files. If these files are missing, restore the listed network files from the completed runs. The private launcher does not read high-gamma neural caches, scores, selected pairs or group estimates.

## Read the results

All new files reside under `/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/results_all_freq/<band>/`, apart from Slurm logs.

| Relative path | What to inspect |
|---|---|
| `basis/audit_summary.csv`, `basis/alignment_audit.csv` | 18 listeners and 250 presentations, including 215 natural clips. Only `sub011` stops at position 12. |
| `basis/screen_qc.csv`, `prediction/screen_qc.csv` | New fold-specific envelope screens for each design |
| `prediction/coverage.csv`, `report/cohorts.csv` | Eligible prediction listeners, pair and family counts |
| `report/full/` | Primary figures and group statistics |
| `report/sensitivity/` | Post hoc check excluding `sub008` when applicable |
| `report/layer_summary.csv`, `report/depth_tests.csv` | Shared network comparisons |
| `report/full/region_tests.csv`, `report/full/between_regions.csv` | Within-region effects and direct matched comparisons |

The number and identity of eligible listeners can change across bands and between fits. Six listeners are required for the two-sided sign-flip tests. With fewer than two eligible prediction listeners the run retains the diagnostic outputs and skips group prediction figures. An empty significant-region summary means no region met that criterion.

**Inference is within band.** The original correction families are retained in each analysis. These outputs do not provide a corrected test across five bands or a direct test of a band difference. See [METHODS.md](METHODS.md) for the two time grids, score definitions and figure guide.
