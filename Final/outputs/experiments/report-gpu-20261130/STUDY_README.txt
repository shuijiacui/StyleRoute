StyleRoute CUDA study - 2026-11-30 (Asia/Shanghai)

MAIN STUDY
72 evaluation pairs x seeds 0/1/2 x Risk/CMA-Landscape/CMA-Compensated = 648 searches.
Global AdaIN at alpha 0.6 is saved once per pair as the shared reference.
Maximum search budget: 80 real evaluations, including baseline and warmup.
CMA-Legacy is optional and is not scheduled.

EXPLORATORY BUDGET STUDY
After the main study: 12 pilot pairs x 3 seeds x 40/80/160 budgets = 108 searches.
Method: CMA-Compensated. Each budget is a separate timed search.
Budget roots: budget40/, budget80/, budget160/.

BACKENDS AND PRECISION
Search environment: .venv-gpu, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130.
GPU: NVIDIA GeForce RTX 5070 Laptop GPU, approximately 8 GiB total VRAM.
AdaIN, VGG scoring and NIMA search scoring use CUDA.
Nonuniformity and local compensation use CPU array operations.
Independent final evaluation uses CPU consistently for all saved outputs.
Search tensors use FP32; TF32 is disabled; cuDNN deterministic mode is enabled.
The environment reuses existing project dependencies without replacing the CPU torch build.

REPORT AND RECORDS
report/index.html: English report refreshed after each complete search batch.
report/*.csv: per-run/per-pair metrics, aggregate results, paired contrasts and grouped tables.
report/figures/: English scientific charts in PNG and vector PDF.
report/comparisons/: real saved outputs and deterministic shared local crops.
evaluation/: PNG outputs, FP32 tensors, JSONL trajectories, region artifacts and checksums.
status.json: supervisor state and current batch.
pipeline.log and pipeline-errors.log: search/evaluation records and errors.
protocol.json and provenance/: frozen settings, source snapshots, versions and validation evidence.

CPU ARCHIVE
outputs/experiments/report-main-20261130 contains 24 completed and evaluated CPU searches.
Those records are preserved separately; CPU and GPU search times are not pooled.
The CUDA formal matrix restarts from the full fixed evaluation list.

PILOT VALIDATION
Three full CUDA pilot searches passed at budget 80.
The pilot is excluded from formal evaluation results.
Earlier CPU timing references are not a new repeated matched hardware benchmark.
See provenance/pilot_gpu_verification.json and provenance/performance_comparison.json.

RESUME FROM THE PROJECT ROOT AFTER THE EXISTING PROCESS HAS EXITED
.\.venv-gpu\Scripts\python.exe -u -m src.experiments.report_pipeline --out-root outputs/experiments/report-gpu-20261130 --seeds 0 1 2 --device cuda --with-budget-study

To request a stop after the current complete batch, create an empty STOP_REQUESTED
file in this study root. Remove that file before running the resume command.

All current partial results are preliminary. Missing outputs are not zero-filled.
