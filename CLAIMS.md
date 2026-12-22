# Claim map and limits
Read claims.csv and expected/checks.json together. Tables are in results/E{number}; plots in results/figures are regenerated views, not copies of typeset artwork. Names depend on the task. TP/FP/TN/FN is the order of every confusion vector.
 
|Internal ID|E1 descriptor prediction|E3 event detection|
|---|---|---|
|B2_Raw208FK|Direct FK|HARM|
|B3_MuJoCoStabilized|MuJoCo|MuJoCo|
|M1_PhysicsRidge|HARM|HARM + Regional Scaling|
 
Regression predicts action statistics, not local collision mass. Scaling changes local speed, retaining its original directional mass. Speed Only is a separate E4 comparator. Peak MAE improves by 0.047 m/s in this sample; the family interval includes zero. P2 local hits are zero on the direct route. Only movements from the historical record are evaluated, not unseen hardware. This is not a test of collision outcomes.
 
## Changes relative to the PC version
The old 1,064 deduplicated groups are not a denominator for this listing-level revision. There are 2,988 catalogue listings, including 92 without physical audit, and 2,553 eligible LinkCraft listings. Family resampling uses 2,206 blocks; shared variants are storage keys. Forty actions/114 runs describe physical maxima only; 61/178 are paired, 69/210 overall. The old fixed-root 474.882 kg statistic is not a validated impact or the revised free-root maximum.
 
The earlier 26.9% mean time and 93.1% coverage cannot be reconstructed as a paired claim: original labels unavailable. A per-work grid cap of 26.9% now retains 3,731/4,752 times, with 91/230 P1 matches. The retrospective 35/74 cap uses 302.65 s instead of 170.93 s. The original video 30-action claim is unavailable; 155/307 is a different localization test, not evidence of injury detection. Controlled windows use method-by-condition hit and target counts derived from the case summaries. No sealed waveform is provided. No claim of raw simulation, full-market trajectory reconstruction, active platform protections, or real injury probabilities.
 
## Verification
Counts and keys are exact; full precision checks use 1e-6 absolute tolerance. Three-decimal printed metrics use half the last unit. Seeds and task contracts: configs/protocol.json; run manifests include process timings. E10 measures a synthetic 251-frame example with warm-up, two eight-example batches per worker count and separately timed DTW plus IO; no speedup requirement. The original 96-trajectory workstation timings are not replicated. Distribution terms are specified in LICENSE and FILE_LICENSES.csv.

## Paper guide

The PC PDF and the revision use different study populations. Match by research question. The revised analyses below do not validate superseded numerical claims.

|Question|PC paper|Revision|Run and inspect under results/|
|---|---|---|---|
|Speed estimation and screening|V-B1, Table IV|V-B1, Fig. 13|E1/metrics.csv, E2/decisions.csv|
|Where does motion occur?|Fig. 4|Figs. 4 and 5|E3/references.csv, E3/curve.csv, E5/pruning_summary.csv|
|Physical interpretation and impact evidence|V-B3–4, Fig. 5, Tables V–VII|V-B3–4, Fig. 5 and physical tables|E0/events.csv, E4/decisions.csv, E8/case_120.csv, E9/physics.csv|
|Selecting diverse actions|Physical State Mapper|Motion groups and sampling|E6/groups.csv, E6/sampling_summary.csv|
|Market distributions|V-C, Figs. 6–10|V-C, Figs. 6–10|E7/listing_results.csv, E7/by_category.csv, E7/event_distribution.csv, E5/hidden.csv, E9/sensitivity.csv|
|Runtime|Cost of auditing|CPU scale experiment|E10/benchmark.csv (synthetic workload)|

### Numerical conventions

E5 ranks all 260 candidates of each held-out action. Its separate random baseline averages 100 permutations per action. The manuscript used platform IDs to derive random streams. The release uses anonymous keys to avoid distributing that mapping. At K=100 the respective random means are 39.58 and 41.17 of 230. Both give 81 speed-ranked hits and 102 full-scan hits. The exact hit vector is verified. Do not compare the two random samples as deterministic results.

E6 recomputes selected cluster unions for all 350 supplied study draws and generates an additional 350 fresh draws from public keys. E9 reconstructs agreement metrics from pooled sufficient statistics. E3 verifies totals for the controlled benchmark from counts by condition. E0 and E8 test the same grade predicates. T1 reports a retained boundary branch, which can differ from the first passing row of the full database.
 
E7 uses the manuscript's 2,000 block draws, sampling 2,206 related-listing blocks with replacement (Python random.Random, seed 20261217). Both unknown A2 listings remain in the denominator. E8 integrates the envelope by the trapezoidal rule over the 50 Hz time grid. The three case means are checked against the separate market descriptors. E1 and E3 use different prediction tasks as shown above.

## Extension experiments (E11–E15)
Run `bash delta/run.sh --full` and `bash delta/run.sh --verify` (included automatically in `bash evaluate.sh`). See `delta/README.md` for full data dictionaries.

|Experiment|Scope|Key verified outputs under `delta/results/`|
|---|---|---|
|E11|PC Table IV & PC Fig. 4|Spearman/Kendall-b correlations `.872/.709`, `.932/.778`, `.674/.488` (n=29), `.339/.224` (n=25); video Sweep Top-1/3 `155/250` & Translation `100/165` of 307 (`1,842` exact ranks); Fig. 4(a) `20/20/19` Top-1 & `29/26/28` Top-3 of 29; Fig. 4(b) review cost `73/115/156` of 580 phases.|
|E12|Revised 29-action budget curve|Reranks all `3,212` source time bins; 26.9% -> 47.3% (`35/74`) raises dense peak coverage `3,731 -> 4,429 / 4,752` and P1 local matches `91 -> 102 / 230` (`89 -> 100` exclusive); `nearest61` reproduces `139/495` P1 matches.|
|E13|Controlled & synthetic bursts|Aggregates archived 400-case counts (`459/600` HARM fine vs `6/600` coarse at IoU >= 0.5) and runs an independent 40-case synthetic waveform benchmark (`56` targets + 8 negative controls: `56/56` fine vs `8/56` coarse).|
|E14|Full 190,550-curve DTW clustering|Reclusters all `190,550` normalized curves via compiled `delta/dtw.c` complete-linkage DTW (band 2, threshold 0.15) into `62,927` clusters (`0` partition difference against reference), plus `64` coarse groups and X2 Lite equal-budget sampling (`873` vs `696` vs `626.26`).|
|E15|Analytic dynamics unit check|Closed-form 72-case check comparing free-floating, fixed-root, and damped-stance directional effective mass plus `<0.001 m/s` unknown handling.|
