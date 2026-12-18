# V5 · Story listening

V5 reanalyzes saved fits. It preserves the original V2 temporal response functions (TRFs) and the V4 held-out squared Pearson correlations, with the source identified in each panel. These are two different fits. A peak in a V2 coefficient does not identify the lag responsible for a V4 prediction gain.

## Run once

Unzip the script package locally. Upload **trf_v5/** including **brain/** into `/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/` alongside the existing results_v2, results_v3 and results_v4 directories. Keep those results in place. From envelope_fit submit

```bash
sbatch trf_v5/run.sh
```

The CPU job requests 8 GB and one hour. It uses the existing data-proc interpreter and reads the original Story 01 WAV for the illustration. No new GPU extraction, HFA preprocessing, ridge fits, or Eelbrain installation are needed. The job writes to **results_v5/**. Check for `COMPLETE V5` in trf_v5_<jobID>.out and `COMPLETE` in results_v5/report.status. A rerun replaces the V5 reports. Do not overlap two submissions.

Look for **V2 TRF mode** in the log.

- **two-stage cluster** uses `results_v2/cache/trf.csv`. V5 checks the saved pair counts against the V2 coverage table. It also checks that the full group and regional means on the original grid reproduce V2 to within 1e−10. It reruns temporal inference for each cohort, including paired L minus G slopes.
- **archived full-cohort max test** uses the full-cohort V2 means, bounds and original adjusted probabilities if that cache is missing. Short ticks have the original maximum-statistic correction. No new V2 clusters are inferred from aggregate curves. The V2 panels in the sensitivity report are unavailable in this mode. All V4 score, network and gain-by-lag analyses still run.

Required V2 tables are filters, region_filters, pair_coverage, region_tests and layer_scores. The version comparison includes V3 when its pair_folds and layer_scores tables are available. The completed native 50 Hz V4 run supplies the pair_folds, pair_gains, pairs_used and layer_scores tables, status files and cohort summaries. V5 reads no raw neural recordings. The two scripts are analysis.py and figures.py.

## Read the figures

Use **full/** for the primary cohort. **sensitivity/** removes sub008 from the neural summaries, a post hoc check prompted by an influential V2 observation. The other listeners keep their original scores. The same eight story families underlie the fixed networks in both folders. No subject is removed from the primary cohort on account of their score.

| Figure | Interpretation |
|---|---|
| Fig1_encoding | Panel D restores the V2 envelope-only curve. E–G show V4 prediction performance against shifted baselines and incremental gains. Decoding awaits the separate collaborator results. |
| Fig2_G_vs_L | Panel A restores the V2 global and within-band filters. Panel B tests the V4 neural preference. C–G show the network layer, depth and cross-network comparisons. |
| Regional_TRFs | Original V2 envelope and rise curves in eligible regions. V2 required at least four families per listener in the region. |
| FigS1_regions_E | Envelope-only tracking versus the shifted model across regions. |
| FigS1_gain | Incremental envelope gain over Mel. The conditional M2 coefficient heatmap uses the original V4 correction. |
| FigS2_regions_G_vs_L | Held-out preference for L or G. Positive M4 − M3 favors L and negative favors G. |
| FigS2_gains | Separate gains of G and L over M2. These tests do not decide which predictor wins. |
| Files ending in _details | Direct regional comparisons using only listener and story-family matches. |
| Files ending in _gain_by_lag | Whole-window gains and additive lag contributions in regions with exploratory BH q < .05. Cluster tests run over all eligible regions before display selection. |
| Version_comparison | Descriptive record of historical preferences in the full cohorts. V2 used error-based R². V3 is rescored by squaring the saved test correlations. V4 uses the archived r². No V2 error-based score enters the V5 prediction tests. |

Brain outlines show axial and sagittal projections of MNI bipolar midpoints. Both hemispheres are superimposed in the sagittal view. Gray points show the anatomical sampling and outlined colored points show the scored pairs. Both map and heatmap color scales use an inverse hyperbolic sine transformation around zero. All pair points are descriptive. The two [Nilearn brain outlines](https://github.com/nilearn/nilearn/tree/0.12.1/nilearn/plotting/glass_brain_files) and their license are included in brain/.

## Why the curves differ

Both versions used the 50 Hz log RMS input with the same 40 ms G and L definitions. V2 used five smooth Gaussian basis functions over 0–400 ms. B included E, summed amplitude, phone and syllable boundaries, Mel and spectral flux. V2 fit E alone, B + G and B + L. Slopes are in HFA standard deviations per original feature unit. B + G and B + L use different predictors and can have different scales. Even a paired slope difference cannot establish which model predicts better.

The V2 horizontal axis uses the archive frame labels. The 64 ms acoustic windows are centered 38 ms before those labels. A coefficient at label lag 40 ms corresponds to 78 ms from the window center on that clock. The earliest Gaussian basis function was centered at 40 ms. The smoothed peak is not a precise latency estimate.

V4 used the window centers, an additional 0.01–8 Hz HFA filter, a revised training-only electrode screen, 31 separate standardized lag weights from −100 to 500 ms, and a different ridge selection criterion. Its numerical comparison uses M1 = Mel, M2 = Mel + E, M3 = M2 + G and M4 = M2 + L. V4 scores are squared within held-out family before averaging. The V4 gain-by-lag plots on this grid are additive contributions to r² differences. They can have either sign. They are distinct from a regression coefficient or a unique contribution estimated by refitting without one lag.

## Statistical interpretation

The choices in V5 follow inspection of earlier results. Describe the new tests as exploratory and report the earlier corrections alongside them. A change in correction cannot establish independent replication.

- Average pairs within listener and family, then families within listener. Count each qualifying listener once. Require at least six listeners for two-sided sign-flip inference. Whole-window group contrasts retain V4 Holm correction. Separate within-region effects and matched between-region differences use their own complete V4 families. V5 verifies agreement with archived tables when present.
- The main regional plots display both **p_holm** and **q_bh** over all five effects in every eligible region. A star marks exploratory Benjamini–Hochberg q < .05. The V4 family of ten within-region tests is unchanged in the supplied data. Benjamini–Hochberg targets false discovery rate under independence or certain positive dependence conditions. The contrasts share predictors and their dependence is uncertain. Holm controls familywise error under arbitrary dependence. Retain both columns when reporting. See the [multiple-testing documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html).
- For TRFs, use a two-sided t threshold at p < .10 to form contiguous same-sign clusters. Flip a listener's sign jointly over the full array. Compare absolute cluster mass with the maximum across signs, times, pooled and regional E, G, L and paired L − G curves. Enumerate all patterns up to global sign symmetry. Only familywise p < .05 receives a bar. Use a separate maximum for the two V4 gain trajectories across all eligible regions. The first threshold defines candidates. Significant clusters do not localize an effect to each lag. See the [FieldTrip tutorial](https://www.fieldtriptoolbox.org/tutorial/stats/cluster_permutation_timelock/).
- The network analysis keeps one sign per held-out family across both networks. Use the maximum absolute t over 48 comparisons covering each network and their paired difference at 12 layers, three four-layer means, and early minus late. The original V4 Holm probabilities remain in v4_p_holm for prior comparisons. A separate cluster test across the three layer series is in layer_clusters.csv. Positive early minus late means stronger L preference in layers 1–4 than 9–12. Intervals resample eight families. Overlapping training sets mean the family sign-flip assumption is approximate. These results describe the two fixed models on these stories.
- All sign flips require sign symmetry under the null and independent units. Confidence bands are pointwise. CSV scores use fractions. Figures report r² in percent and gains in percentage points.
