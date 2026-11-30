CMA-Legacy supplement - 2026-11-30

Scope: 72 evaluation pairs x seeds 0/1/2 = 216 additional CUDA searches.
Maximum budget: 80 real candidate evaluations per search, including baseline and warmup.
Reference: outputs/experiments/report-gpu-20261130, completed earlier.
Only the search method list changes in the derived experiment configuration.
The team configuration, images, weights, region settings, sigma and scoring settings
are checked against the frozen reference.

REPORTS
report/index.html: standalone CMA-Legacy quality, reliability, cost and search curves.
combined/report/index.html: AdaIN, Risk, CMA-Legacy, CMA-Landscape and CMA-Compensated,
using only pairs with all three planned Legacy seeds completed and evaluated.
combined/report/scoring_ablation.csv: paired Landscape-minus-Legacy differences and
95% scene-stratified content-cluster bootstrap intervals (2,000 samples).
combined/report/scoring_ablation_pairs.csv: the underlying seed-averaged pair differences.
combined/report/figures/scoring_ablation.png and .pdf: English paired-ablation figures.
combined/report/comparisons/: all-method exact saved-image comparisons and shared crops.

The reference experiment is reused, not rerun or overwritten.
For each new run, the workflow checks frozen source/evaluator fingerprints, common
search settings, input identity, equal region arrays and exactly equal FP32 AdaIN
baseline arrays before combining the reports.

INTERPRETATION
This is a scoring-configuration replacement study: Legacy optimizes Q and S;
Landscape optimizes A, U and Q. Final fallback thresholds also differ (1e-9 vs 0.002).
The J values from the two objective definitions must not be compared directly.
All outputs use common final NIMA, U, MUSIQ-AVA and contour evaluation on CPU.
Search uses the original CUDA environment and FP32 with TF32 disabled.
Automatic aesthetic scores do not establish human preference.
All report text and chart annotations are English.

PROGRESS AND RESTART
status.json: active batch, completed search count and matched complete pairs.
pipeline.log: search and evaluation records.
pipeline-errors.log: errors, if any.
provenance/: frozen source/configuration snapshots and supplement workflow.
supplement_protocol.json: reference linkage and the supplemental protocol.

From the project root, resume only after the existing process has exited:
.\.venv-gpu\Scripts\python.exe -u outputs/experiments/report-legacy-20261130/run_supplement.py

An empty STOP_REQUESTED file in this study root requests a stop after the current
complete pair batch. Remove the file before resuming.
