# Final GPU experiment results - 2026-11-30

Completed study: **648 evaluation searches + 108 exploratory pilot-budget searches = 756 searches**. All outputs were independently re-evaluated; no planned runs or referenced local artifacts were missing. All final outputs satisfied the style-error constraint. Finished at 10:30 on 2026-11-30 (Asia/Shanghai).

## Reports and tables

- [Complete HTML report](report/index.html): download this directory and open the HTML locally; GitHub does not render repository HTML as a website.
- [Overall results](report/overall_results.csv), [paired ablations](report/paired_ablations.csv), [reliability and cost](report/reliability_and_cost.csv).
- [Per-run metrics](report/run_metrics.csv), [seed-averaged pair metrics](report/pair_metrics.csv), [scene results](report/scene_results.csv), [style results](report/style_results.csv).
- [Pilot budget table](report/budget_results.csv) and detailed [40](budget40/report/index.html), [80](budget80/report/index.html), [160](budget160/report/index.html) reports.
- [English PNG/PDF figures](report/figures), [exact saved-image comparisons](report/comparisons), [completion audit](report/completion_audit.json).

## Main study

72 fixed evaluation pairs (18 content photographs x 4 shared style references), three scenes, seeds 0/1/2, maximum budget 80. Global AdaIN at alpha 0.6 is the shared baseline; Risk, CMA-Landscape and CMA-Compensated each have 216 search runs. CMA-Legacy was not scheduled.

Changes below are relative to the same pair's AdaIN baseline. Seeds are averaged within pairs before aggregation.

| Method | NIMA change ↑ | Nonuniformity change ↓ | Q / Q0 ↓ | MUSIQ change ↑ | Search time (s) |
|---|---:|---:|---:|---:|---:|
| AdaIN | +0.0000 | +0.0000 | 1.0000 | +0.0000 | Not timed |
| Risk | +0.0164 | -0.0956 | 0.9869 | +0.0163 | 5.0 |
| CMA-Landscape | +0.2478 | -0.6581 | 1.0009 | +0.0397 | 37.1 |
| CMA-Compensated | +0.2245 | -0.7112 | 0.9980 | +0.0349 | 43.2 |

CMA methods obtain larger mean NIMA gains and U reductions than Risk. Adding compensation further reduces U by 0.0531 and Q/Q0 by 0.00295 relative to CMA-Landscape, while reducing the mean NIMA gain by 0.0234. The paired MUSIQ difference has a bootstrap interval spanning zero. This is a quality trade-off, not evidence that compensation improves every metric.

Confidence intervals use 2,000 scene-stratified content-cluster bootstrap samples. Shared style combinations and repeated seeds are not treated as independent content photographs. Risk changes both the search space and objective; it is a system baseline, not an isolated CMA-ES ablation. Different objective J definitions are not compared directly.

## Exploratory pilot budget study

12 pilot pairs x three seeds at each budget, using CMA-Compensated. Pilot and evaluation results are not pooled.

| Budget | NIMA change ↑ | Nonuniformity change ↓ | MUSIQ change ↑ | Search time (s) |
|---:|---:|---:|---:|---:|
| 40 | +0.1026 | -0.3764 | +0.0872 | 25.3 |
| 80 | +0.1792 | -0.4828 | +0.1169 | 47.0 |
| 160 | +0.2586 | -0.5490 | +0.1259 | 90.3 |

Increasing the budget improves the mean optimized quality measures, with smaller additional U and MUSIQ gains from 80 to 160 while search time nearly doubles.

## Figures

![Quality distributions](report/figures/quality_distributions.png)

![Search curves](report/figures/search_curves.png)

![Budget comparison](report/figures/budget_comparison.png)

All chart titles, axes, legends and annotations are English. Main results include seven PNG/PDF chart sets and nine comparison sheets; each budget report includes six chart sets and nine comparison sheets.

## Data availability and reproducibility

This upload contains all generated report files, all run/pair/aggregate metrics, complete raw search trajectories and result metadata in the four ZIP archives below, frozen source/configuration snapshots, checkpoint fingerprints, software versions and the complete pipeline log. Original record contents and hashes are preserved.

- [main_search_records.zip](records/main_search_records.zip): 1656 JSON/JSONL record files.
- [budget40_search_records.zip](records/budget40_search_records.zip): 132 JSON/JSONL record files.
- [budget80_search_records.zip](records/budget80_search_records.zip): 132 JSON/JSONL record files.
- [budget160_search_records.zip](records/budget160_search_records.zip): 132 JSON/JSONL record files.

Extract the record ZIPs into this study directory to restore their original `evaluation/` and `budget*/pilot/` paths. Stored paths in summaries are project-relative to `Final/` (for example, `outputs/experiments/report-gpu-20261130/...`).

**Excluded from this report/data upload:** the full per-run PNG collection, full-precision image tensors and region NPZ arrays (approximately 3 GB together). They remain preserved in the original local experiment directory. The selected visual comparison sheets are included. Checkpoints, environments and CUDA installer wheels are also excluded. New image inference or re-scoring from FP32 tensors requires the local artifacts or a rerun; the included measurements and trajectories support numerical audit without those image tensors.

Search used an RTX 5070 Laptop GPU with PyTorch 2.14.1+cu130 and FP32 (TF32 disabled). Nonuniformity, compensation and common final independent re-evaluation used CPU. CPU timing records are kept separately and are not pooled with CUDA timing.

The curated dataset is small and non-random; pilot and evaluation share style references. NIMA and MUSIQ both use AVA data and do not establish human preference. SLIC regions need not be semantic, and reduced nonuniformity can suppress desired artistic texture.

## Image attribution and licenses

See [image attributions](IMAGE_ATTRIBUTIONS.csv), the [original attribution record](provenance/snapshot/resources/images/ATTRIBUTION.md), and [third-party notices](THIRD_PARTY.md). Each source image retains its original license; there is no blanket CC0 license for the photo collection. Comparison sheets contain source images and derivatives.

## CMA-Legacy supplement and five-method results

The optional CMA-Legacy supplement is now complete: 216 additional searches on the same 72 evaluation pairs and three seeds. See the [final five-method summary](../report-legacy-20261130/README.md), [paired scoring-ablation table](../report-legacy-20261130/combined/report/scoring_ablation.csv), and [combined English HTML report](../report-legacy-20261130/combined/report/index.html). The original GPU study and pilot-budget results above remain the original experiment record.
