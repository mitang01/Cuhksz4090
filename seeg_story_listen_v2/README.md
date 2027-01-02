# Mandarin prosody and context · group SEEG analysis

Copy all `bs_*` files, including **bs_tones.csv**, directly into `/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/`. The Python scripts are independent of the previous envelope package. Only the numbered shell scripts need to be submitted. No package installation or interactive Python is required.

## Submit the jobs

Use a separate `sbatch` submission for each file. Wait for job 01 to succeed, then submit 02 and 03. Wait for both, including all 18 tasks of 03, before 04. Submit 05 after every task of 04 has finished. Submitting all five together without dependencies can start them out of order.

```bash
sbatch bs_01_audit.sh
# After 01 completes
sbatch bs_02_context.sh
sbatch bs_03_neural.sh
# After 02 and every task of 03 complete
sbatch bs_04_fit.sh
# After every task of 04 completes
sbatch bs_05_group.sh
```

| Job | Work | CPUs | RAM | Wall limit |
|---|---|---:|---:|---:|
| 01 | Validate annotations, WAVs, DC05 and anatomy | 2 | 10 GB | 2 h |
| 02 | Extract offline GPT-2 with 1 GPU and calculate fold-specific PCs | 4 | 16 GB | 3 h |
| 03 | Preprocess and screen each listener | 1 per task | 16 GB | 6 h |
| 04 | Fit nested TRFs and calculate listener contributions | 4 per task | 16 GB | 12 h |
| 05 | Run group tests and draw figures | 2 | 12 GB | 2 h |

These resource requests are estimates. Both arrays limit concurrency to three tasks. All jobs target `gpu3node` and `gpu05`, attempt `conda activate data-proc` and use the known environment path. Only 02 requests a GPU. Logs are written next to the scripts. A successful job ends with `COMPLETE bs_...`. To retry one failed array task, edit its job's `#SBATCH --array=0-17%3` to the affected zero-based index, submit it and restore the original range. For example, index 8 is sub011.

All results go under **boundary_results/**. A new audit invalidates earlier stage markers. After an audit rerun, rerun 02–05. After rerunning 02, rerun 04–05. After rerunning 03, rerun the affected tasks of 04 and then 05. Avoid overlapping reruns. Use a fresh output directory for a different study version to keep older plots separate. Job 05 can be resubmitted to refresh figures without refitting.

## Input checks before interpreting results

- Job 01 reads `/share/workspace3/ieeg/seeg/story_listen_v2/event_stimuli.csv` and `stimuli_wav/`. It pairs all 28 rows by numeric suffix, strips whitespace, and checks the 14 names. HDF5 files are opened read-only from `subNNN/nk_story.h5`, with the conversion review folder as fallback. Corrected `story_blocks` determine which detections to retain. Each saved pair of boundaries must agree with a block redetected from the native DC05 channel using the converter's thresholds.
- Verify **qc/alignment.csv**. The recording time of WAV zero equals the first rise minus onset silence. Expected voice end equals WAV zero plus WAV duration minus offset silence. The last fall is a timing check. A residual outside −3 to +0.5 s, overlapping WAVs or incomplete coverage stops the audit. This is a gross check. Inspect unexpected residuals even when the audit passes. No time stretching is applied.
- The expected cohort has 250 presentations, including 215 natural clips across listeners. The first 12 positions for sub011 include story17 and omit story18 and story03. The other 17 listeners have all 14. Job 01 uses the cluster CSV. A local copy had zero silences for story18 while an earlier audit recorded 1.080 and 0.191 s. With two zeros the code flags this row and skips that playback's optional correlation.
- Provide one **real** `<clip>.prosodic_word_depth.tsv` or `<clip>.tsv` per natural clip, under `prosodic_word_depth/` next to the scripts or `/share/home/mitan/seeg_story_listen_v2/prosodic_word_depth/`. Edit `PROSODY` in `bs_config.py` if needed. Different versions of one file cause an error. Required columns are `syllable`, `start`, `end`, `boundary_strength_after` and `prominence`. Times use the full WAV in seconds. Check **qc/annotations.csv** and **qc/events.csv**.
- The accompanying tone table uses your 12 TextGrids. It encodes a unique phone-tier contour whose phone midpoint falls within the character interval. Codes 1–4 correspond to ˥, ˧˥, ˨˩˦ and ˥˩. Code 0 means unmarked or ambiguous and is the reference category. This is an annotation-based tone control. Its accuracy depends on the phone tier. Transcript checksums protect against reordered characters. There are 5,641 characters after removing three punctuation-only intervals, with 558 unmarked. No TextGrid installation or extra remote annotations are needed beyond the prosody TSVs.
- Job 02 searches `/share/home/mitan/models` for the [Chinese GPT-2 base checkpoint](https://huggingface.co/uer/gpt2-chinese-cluecorpussmall/blob/main/config.json). If discovery is ambiguous, set `CHINESE_GPT2` in job 02 to the exact model folder with weights, config.json and vocab.txt. Check **qc/gpt2.json**. The script uses direct vocabulary IDs for the verified single Chinese characters, no padding or special tokens, and no context from another clip. It checks a causal prefix and retains all 12 transformer outputs.
- Native and MNI files must be `sub-001_electrodes.tsv` and `sub-001_space-MNI152NLin2009cAsym_electrodes.tsv` for sub001, analogously for each listener. Review **qc/contacts.csv**, **qc/pairs.csv** and **qc/eligible.csv**. Optional `channel_map.csv` has columns `subject,name,code` for verified NK code overrides. Optional `exclude_contacts.csv` has columns `subject,name,reason` for clinical or technical exclusions. Put either beside the scripts before job 01. Automated QC cannot determine seizure onset zones or identify every epileptiform discharge. Use available clinical review and exclusion lists.
- The scripts keep adjacent same-shaft gray-matter pairs with matching AAL3 labels and hemisphere, valid coordinates and unambiguous inputs. Both hemispheres are pooled within the same anatomical label. The coverage plot uses MNI midpoints.

## Analysis decisions

**Signal and independent screen.** The pipeline subtracts bipolar contacts, masks saturation, flat traces and extreme robust deviations in level, slope and HGA, interpolates for filtering only, and excludes masked samples with a 300 ms guard. It uses padded zero-phase filtering, a 1 Hz high-pass, 50/100/150 Hz notches, eight 10 Hz bands from 70 to 150 Hz, mean log Hilbert amplitude, 15 Hz low-pass and a 50 Hz analysis grid. Require at least 80% clean samples per available natural clip and in the independent localizer. The localizer correlates HGA with story17 log RMS averaged over prespecified 60–180 ms response delays. It tests positive tracking against all circular shifts with a fixed artifact mask and applies Benjamini–Hochberg correction within listener at q < 0.05. Story18 is diagnostic only. This definition can miss language-responsive sites with weak envelope tracking and does not demonstrate speech selectivity. See [Oganian & Chang](https://escholarship.org/uc/item/9xg583fx) and [intracranial speech methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11661434/) for related preprocessing approaches. The exact thresholds and localizer are choices for this dataset.

**Prediction.** Independent clips are never convolved across boundaries. The three chs_story4_pt8 clips stay together, as do the three szdt clips. Leave one family out for testing and one further family out for validation. Eight families are available normally and seven for sub011. Training splits determine centering, scaling, PCA and model tuning. The shared PCA cache uses 20 components per layer. Within each outer split, choose a common layer by the additive context model's mean inner R² across validation families and responsive pairs. Each model gets its own ridge penalty on the same inner splits. The 0–400 ms prediction filters use linear temporal basis functions spaced by 100 ms. R² is one minus squared prediction error divided by held-out total sum of squares around the held-out mean. Negative values and differences are retained. Family scores are averaged equally within pair, then pairs within listener and region. No individual inferential reports are generated.

**RQ1.** A includes 16 log-mel bands, log RMS and change, spectral flux, voicing, relative F0 and change, syllable onsets and offsets, duration, following pause, syllable and following energy, pitch, tone and terminal status. B and P are standardized boundary strength and prominence impulses at offsets. M0, M1, M2 and M3 use A, A+B, A+P and A+B+P. Unique B, unique P and joint effects are M3−M2, M3−M1 and M3−M0. The midpoint comparison includes a matched unweighted midpoint impulse in both models.

**RQ2.** Quartile displays keep ties together and use no local baseline. The continuous response is standardized within clip. A simultaneous unpenalized FIR regression estimates B, P and B−P from −500 to +500 ms in 20 ms steps, accounting for overlaps. Raw includes event intercepts. Adjusted adds acoustic, timing, tone and neighboring-event controls. The no-pause model estimates separate response functions for uninterrupted events (gap ≤1 ms, nonterminal) and other events, retaining overlapping responses. Summary windows are [−200, 0) and [0, 300) ms. Negative lags and zero-phase filtering warrant caution about timing.

**RQ3.** MA contains the controls, B, P, preceding B, preceding energy and pause, a clip-initial flag and context C. MB adds current B × C, MC adds preceding B × C, MD adds both. All use the target offset. The preceding interaction is zero at clip start. Joint, current and preceding contrasts are MD−MA, MD−MC and MD−MB. Sensitivity models add current and preceding energy × C and pause × C. A significant negative ΔR² means worse prediction. An interaction cannot establish a specific context reset mechanism.

**Figure 4e.** The comparison removes C and both interactions together. The held-out squared-error reduction over [0, 300) ms is normalized by that test family's HGA variance for the pair. Matching uses within-clip strata for pause presence, duration, energy, following energy and pitch. Each stratum contributes equal total weight per quartile, set by its smallest quartile. Unsupported strata are omitted. Check **matching_diagnostics.csv** for retained weights and residual differences. This is an exploratory conditional summary. Overlapping windows can include neighboring responses.

## Group outputs

- **coverage.csv** and **localizer.csv** report usable coverage across all regions. **listener_contributions.csv** gives the inputs to the group tests. Pairwise intermediate files in `fits/` support reproducibility.
- **group_tests.csv** reports exact two-sided participant sign-flip p values, Holm-adjusted p values and 10,000-resample participant-bootstrap 95% intervals. A minimum of six independent listeners is required to test a region. STG (`Temporal_Sup`) is primary. Within each RQ, the remaining regions share a separate correction family across regions and contrasts. Sensitivity tests form separate families under the same STG versus regional split. Display-only quantities have no p value.
- **time_tests.csv** gives two-sided max-|t| p values over lags and the B, P and B−P contrasts. Participant signs are synchronized across regions with different coverage. Adjusted and sensitivity curves use separate families, each split between primary and regional analyses. Bootstrap bands are pointwise. Small n limits attainable significance. Inference assumes independent listeners and sign-symmetric effects under the null, conditional on these stimuli.
- **figures/** contains Fig1_paradigm, Fig2_encoding, Fig3_dynamics, Fig4_context and regional dynamics panels, in vector PDF and 450 dpi PNG. Stars use corrected tests only. A dash denotes an untested contrast. Colored strips denote corrected time samples. No STG fallback region is selected from favorable results. On systems without a supported Chinese font, the example uses pinyin. The optional region-specific figures are still group analyses.
- A completed set has **qc/figures.status** ending in **COMPLETE** for the current run ID. If no pair passes, the group job writes coverage and stops before creating inferential figures.

## Validation scope

Local checks used your actual event CSV, all WAVs, 12 TextGrids, the exemplar prosody TSV, both anatomy tables per listener and historical trigger and channel reports. Synthetic NK samples, DC05 traces, other prosody values and embedding arrays exercised the remaining code, including reduced-grid nested fits, group statistics and figure rendering. Actual cluster HDF5 contents, full model inference, GPU compatibility, remaining TSVs and Slurm scheduling still require the remote run. No simulated findings are included in the deliverables.
