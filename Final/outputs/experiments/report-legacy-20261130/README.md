# CMA-Legacy supplement and final five-method ablation

**Complete: 216 additional CUDA searches, 72 matched evaluation pairs, seeds 0/1/2, budget 80.** All outputs were re-evaluated with common metrics. The combined study includes 864 search runs (the prior 648 runs plus this supplement) and one shared AdaIN baseline per pair. The separate 108-run pilot budget study remains in the [original GPU results](../report-gpu-20261130/README.md). Total completed searches across the main, supplemental and pilot-budget studies: 972. The supplement finished at 12:44 on 2026-11-30 (Asia/Shanghai), without errors or missing outputs.

## Reports and data

- [Combined five-method HTML report](combined/report/index.html) and [standalone CMA-Legacy report](report/index.html). Download the result directories and open HTML locally; GitHub does not publish repository HTML as a website.
- [Five-method quantitative table](combined/report/overall_results.csv), [per-run metrics](combined/report/run_metrics.csv), [pair means](combined/report/pair_metrics.csv), [scene analysis](combined/report/scene_results.csv), [style analysis](combined/report/style_results.csv), [reliability and cost](combined/report/reliability_and_cost.csv).
- [Paired scoring ablation with 95% intervals](combined/report/scoring_ablation.csv) and [underlying paired differences](combined/report/scoring_ablation_pairs.csv).
- [English PNG/PDF figures](combined/report/figures), [nine exact-image comparison sheets](combined/report/comparisons), [completion audit](combined/report/completion_audit.json).

## Final quantitative results

Changes are relative to the same pair's global AdaIN output at alpha 0.6. Seeds are averaged within pairs, then all 72 pair means are averaged.

| Method | NIMA change ↑ | Nonuniformity change ↓ | Q / Q0 ↓ | MUSIQ change ↑ |
|---|---:|---:|---:|---:|
| AdaIN | +0.0000 | +0.0000 | 1.0000 | +0.0000 |
| Risk | +0.0164 | -0.0956 | 0.9869 | +0.0163 |
| CMA-Legacy | +0.0168 | -0.1179 | 0.9870 | +0.0163 |
| CMA-Landscape | +0.2478 | -0.6581 | 1.0009 | +0.0397 |
| CMA-Compensated | +0.2245 | -0.7112 | 0.9980 | +0.0349 |

| Method | Coordination cost S ↓ | Fallback rate | Search time (s) |
|---|---:|---:|---:|
| AdaIN | 0.0000 | Not applicable | Not timed |
| Risk | 0.0081 | 54.2% | 5.04 |
| CMA-Legacy | 0.0069 | 57.4% | 4.06 |
| CMA-Landscape | 0.1200 | 0.0% | 37.13 |
| CMA-Compensated | 0.1167 | 0.0% | 43.18 |

All final outputs satisfy the fixed style-error constraint T <= 1.05 T0. Fallback depends on each method's own objective and threshold, so it is not a common quality success rate.

## Scoring-configuration ablation

The following differences are **CMA-Landscape minus CMA-Legacy**, paired by input and seed before averaging within each pair. Intervals use 2,000 scene-stratified content-cluster bootstrap samples.

| Metric | Mean paired difference | 95% interval |
|---|---:|---:|
| NIMA change | +0.23104 | [+0.19140, +0.27301] |
| Nonuniformity change | -0.54016 | [-0.71513, -0.38335] |
| Q / Q0 | +0.01388 | [+0.01066, +0.01744] |
| T / T0 | -0.04479 | [-0.07007, -0.02266] |
| MUSIQ change | +0.02342 | [-0.02285, +0.06507] |
| Contour F1 change | -0.01421 | [-0.01758, -0.01058] |
| Coordination cost S | +0.11314 | [+0.10109, +0.12557] |
| Search time (seconds) | +33.07033 | [+30.22602, +35.78508] |
| Fallback rate | -0.57407 | [-0.65289, -0.47685] |

The Landscape scoring configuration increases mean NIMA by 0.2310 and reduces U by 0.5402, but increases Q/Q0 by 0.01388 and coordination cost S by 0.11314, while reducing contour F1 by 0.01421. Its MUSIQ difference is +0.02342 with an interval spanning zero; consistent improvement on this additional aesthetic proxy is not established. These results describe a quality and runtime trade-off.

This comparison changes the objective composition (Q and S versus A, U and Q) and final fallback threshold (1e-9 versus 0.002). It is a scoring-configuration replacement study, not an isolated single-term ablation. Different J definitions must not be compared directly. Risk versus CMA-Legacy also changes both parameter space and search strategy. NIMA and MUSIQ share AVA training data and do not establish human preference.

## Figures

![Paired scoring ablation](combined/report/figures/scoring_ablation.png)

![Five-method quality distributions](combined/report/figures/quality_distributions.png)

![Reliability and computational cost](combined/report/figures/reliability_and_cost.png)

All chart titles, axes, legends and annotations are English. The combined report includes seven PNG/PDF figure sets and nine comparison sheets; the standalone Legacy report includes six figure sets.

## Reproducibility and scope

The previous GPU experiment is reused without re-searching or overwriting it. Before a pair enters the combined report, the workflow checks model/evaluator fingerprints, shared search settings, input identity, frozen team configuration, equal region arrays and exactly equal FP32 AdaIN baseline arrays. All 72 pairs passed these checks. Search uses the original CUDA environment and FP32 with TF32 disabled; common final NIMA, U, MUSIQ and contour evaluation uses CPU.

[Raw Legacy search records](records/cma_legacy_search_records.zip) contain 792 original JSON/JSONL files for all 216 supplementary searches. Extract this archive into the present study directory to restore `evaluation/` paths. Earlier trajectories remain in the [original GPU record archives](../report-gpu-20261130/records). Summary paths are relative to the `Final/` project root.

Frozen source/configuration snapshots, a copy of the supplemental workflow, checksums and the complete pipeline log are included. Combined metric tables contain all four search methods and the shared baseline.

As previously agreed, this upload excludes the full per-run PNG collection, FP32 image tensors and region NPZ arrays; these remain preserved locally. Selected comparison sheets are included. Checkpoints, virtual environments and installers are excluded. Re-running image inference or re-scoring FP32 outputs requires the original local artifacts or a reproducible rerun.

Image attribution: [CSV](IMAGE_ATTRIBUTIONS.csv), [original source/permission record](provenance/snapshot/resources/images/ATTRIBUTION.md), [third-party notices](THIRD_PARTY.md). Each source image retains its original license.
