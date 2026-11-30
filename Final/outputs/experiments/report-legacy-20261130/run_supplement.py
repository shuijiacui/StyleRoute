"""Run only CMA-Legacy and build a paired English report against frozen GPU results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.analysis.report_bundle import (  # noqa: E402
    METRICS,
    build_report,
    clustered_interval,
    csv_file,
    html_table,
    pair_means,
    save_figure,
)
from src.experiments.report_pipeline import (  # noqa: E402
    FinalEvaluator,
    snapshot,
    verify_snapshot,
)
from src.project import file_sha256, project_path, utc_now, write_json  # noqa: E402

METHODS = ["risk", "cma_legacy", "cma_landscape", "cma_compensated"]


def scoring_contrasts(records, seeds):
    """Use only complete matched seed sets; differences are Landscape minus Legacy."""
    seen = set()
    seed_sets = {}
    for row in records:
        identity = row["pair_id"], row["method"], row["seed"]
        if identity in seen:
            raise ValueError("Duplicate pair/method/seed in scoring comparison")
        seen.add(identity)
        seed_sets.setdefault(identity[:2], set()).add(row["seed"])
    means = {(r["pair_id"], r["method"]): r for r in pair_means(records)}
    paired = []
    for (pair_id, method), legacy in means.items():
        if method != "cma_legacy":
            continue
        key = pair_id, "cma_landscape"
        if (
            key not in means
            or seed_sets[pair_id, method] != set(seeds)
            or seed_sets[key] != set(seeds)
        ):
            continue
        landscape = means[key]
        paired.append(
            {
                "pair_id": pair_id,
                "scene": legacy["scene"],
                "content_id": legacy["content_id"],
                **{
                    metric: landscape[metric] - legacy[metric]
                    for metric in (*METRICS, "S", "elapsed_s", "fallback")
                },
            }
        )
    table = []
    for metric in (*METRICS, "S", "elapsed_s", "fallback"):
        if not paired:
            continue
        low, high = clustered_interval(paired, metric)
        table.append(
            {
                "contrast": "CMA-Landscape minus CMA-Legacy",
                "metric": metric,
                "paired_count": len(paired),
                "mean_difference": float(np.mean([r[metric] for r in paired])),
                "ci_low": low,
                "ci_high": high,
            }
        )
    return paired, table


def verify_pair(reference_row, legacy_row):
    """Require the same frozen model, evaluator, input identity, regions and FP32 baseline."""
    before = json.loads(project_path(reference_row["result_metadata"]).read_text(encoding="utf-8"))
    after = json.loads(project_path(legacy_row["result_metadata"]).read_text(encoding="utf-8"))
    for key in ("source_fingerprint", "evaluator_fingerprint"):
        if before[key] != after[key]:
            raise ValueError(f"Reference mismatch: {key}")
    for key in ("budget", "seed", "sigma", "scoring", "levels", "landscape", "calibration"):
        if before["search_config"][key] != after["search_config"][key]:
            raise ValueError(f"Search setting mismatch: {key}")
    for filename in ("config.json", "input_manifest.json"):
        left = json.loads(
            (project_path(reference_row["artifact_dir"]) / filename).read_text(encoding="utf-8")
        )
        right = json.loads(
            (project_path(legacy_row["artifact_dir"]) / filename).read_text(encoding="utf-8")
        )
        if left != right:
            raise ValueError(f"Pair input/configuration mismatch: {filename}")
    for filename in ("default.npz", "regions.npz"):
        with np.load(project_path(reference_row["artifact_dir"]) / filename) as left:
            with np.load(project_path(legacy_row["artifact_dir"]) / filename) as right:
                if set(left.files) != set(right.files):
                    raise ValueError("Array artifact keys differ")
                for key in left.files:
                    if not np.array_equal(left[key], right[key]):
                        raise ValueError(f"Pair array mismatch: {filename}:{key}")


def combine(reference, root, seeds, validated):
    combined = root / "combined"
    old = json.loads((reference / "evaluation/summary.json").read_text(encoding="utf-8"))
    new = json.loads((root / "evaluation/summary.json").read_text(encoding="utf-8"))
    old_cache = json.loads((reference / "report/measurements.json").read_text(encoding="utf-8"))
    new_cache = json.loads((root / "report/measurements.json").read_text(encoding="utf-8"))
    old_lookup = {(r["pair_id"], r["method"], r["seed"]): r for r in old["runs"]}
    complete = {
        pair_id
        for pair_id in {r["pair_id"] for r in new["runs"]}
        if {r["seed"] for r in new["runs"] if r["pair_id"] == pair_id} == set(seeds)
    }
    for row in new["runs"]:
        if row["run_id"] not in validated:
            verify_pair(old_lookup[row["pair_id"], "cma_landscape", row["seed"]], row)
            validated.add(row["run_id"])
    raw = [r for r in old["runs"] + new["runs"] if r["pair_id"] in complete]
    measured = [r for r in old_cache["runs"] + new_cache["runs"] if r["pair_id"] in complete]
    baselines = [r for r in old_cache["baselines"] if r["pair_id"] in complete]
    write_json(
        combined / "protocol.json",
        {
            "search_device": "cuda",
            "final_evaluation_device": "cpu",
            "seeds": seeds,
            "methods": METHODS,
            "reference_root": str(reference.relative_to(PROJECT)),
            "scope": "Matched complete pairs only; prior outputs are reused without re-searching.",
        },
    )
    write_json(combined / "evaluation/summary.json", {**old, "runs": raw, "skipped": []})
    write_json(
        combined / "report/measurements.json",
        {
            **old_cache,
            "runs": measured,
            "baselines": baselines,
            "updated_at": utc_now(),
        },
    )
    build_report(combined, "evaluation", len(seeds), 72, METHODS)
    pairs, table = scoring_contrasts(measured, seeds)
    csv_file(combined / "report/scoring_ablation_pairs.csv", pairs)
    csv_file(combined / "report/scoring_ablation.csv", table)
    if pairs:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        metrics = ("delta_A", "delta_U", "Q_ratio", "delta_MUSIQ", "S", "elapsed_s")
        labels = (
            "NIMA change difference",
            "Nonuniformity change difference",
            "Structure ratio difference",
            "MUSIQ change difference",
            "Coordination cost difference",
            "Search-time difference (seconds)",
        )
        for ax, metric, label in zip(axes.flat, metrics, labels):
            ax.boxplot([r[metric] for r in pairs])
            ax.axhline(0, color="gray", ls="--", lw=0.8)
            ax.set_xticks([1], ["Landscape - Legacy"])
            ax.set_title(label)
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle("Paired scoring-configuration ablation: seed means within each pair")
        save_figure(fig, combined / "report/figures", "scoring_ablation")
    section = (
        "<h2>Scoring-configuration ablation</h2>"
        "<p>All differences below are CMA-Landscape minus CMA-Legacy. Only pairs with "
        "all three planned seeds in both methods are included. Positive NIMA/MUSIQ changes "
        "favor Landscape; negative U, Q-ratio and coordination-cost changes favor Landscape. "
        "Style error remains a constraint rather than a universal quality ranking.</p>"
        "<p>This contrast changes the objective terms (Q and S versus A, U and Q) and the "
        "final fallback threshold (1e-9 versus 0.002). It does not isolate a single objective "
        "term. Different objective J definitions are not compared directly.</p>"
        + html_table(
            table,
            [
                ("metric", "Metric"),
                ("paired_count", "Matched pairs"),
                ("mean_difference", "Mean difference"),
                ("ci_low", "95% CI lower"),
                ("ci_high", "95% CI upper"),
            ],
        )
    )
    if pairs:
        section += "<img src='figures/scoring_ablation.png' alt='Paired scoring ablation'>"
    page = combined / "report/index.html"
    temporary = page.with_name("ablation-update.html")
    temporary.write_text(
        page.read_text(encoding="utf-8").replace("</html>", section + "</html>"), encoding="utf-8"
    )
    temporary.replace(page)
    return len(complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="outputs/experiments/report-gpu-20261130")
    parser.add_argument("--out-root", default="outputs/experiments/report-legacy-20261130")
    args = parser.parse_args()
    torch.set_num_threads(4)
    reference, root = project_path(args.reference).resolve(), project_path(args.out_root).resolve()
    root.relative_to(PROJECT)
    root.mkdir(parents=True, exist_ok=True)
    reference_protocol = json.loads((reference / "protocol.json").read_text(encoding="utf-8"))
    verify_snapshot(reference, reference_protocol)
    seeds = reference_protocol["seeds"]
    derived = root / "legacy_configuration.json"
    experiment = json.loads((reference / "provenance/experiment.json").read_text(encoding="utf-8"))
    experiment["methods"] = ["cma_legacy"]
    if not derived.exists():
        write_json(derived, experiment)
    elif json.loads(derived.read_text(encoding="utf-8")) != experiment:
        raise ValueError("Supplement configuration differs from the frozen reference")
    protocol = snapshot(root, derived, seeds, False, "cuda")
    if file_sha256(root / "provenance/team.json") != file_sha256(
        reference / "provenance/team.json"
    ):
        raise ValueError("GPU team configuration differs from the reference")
    workflow_hash = file_sha256(__file__)
    workflow_snapshot = root / "provenance/supplement_workflow.py"
    if workflow_snapshot.exists() and file_sha256(workflow_snapshot) != workflow_hash:
        raise ValueError("Supplement workflow changed; choose a new output root")
    if not workflow_snapshot.exists():
        shutil.copyfile(__file__, workflow_snapshot)
    write_json(
        root / "supplement_protocol.json",
        {
            "reference_root": args.reference,
            "methods": ["cma_legacy"],
            "seeds": seeds,
            "budget": experiment["budget"],
            "expected_searches": 216,
            "workflow_sha256": workflow_hash,
            "reference_experiment_sha256": file_sha256(reference / "provenance/experiment.json"),
            "comparison": "CMA-Landscape minus CMA-Legacy; common metrics; paired seed means",
        },
    )
    state = {
        "status": "initializing",
        "pid": os.getpid(),
        "started_at": utc_now(),
        "expected_searches": 216,
        "reference_root": args.reference,
    }

    def status(**values):
        state.update(values, updated_at=utc_now())
        write_json(root / "status.json", state)

    try:
        status()
        build_report(root, "evaluation", len(seeds), 72, ["cma_legacy"])
        evaluator, validated = FinalEvaluator(), set()
        manifest = json.loads(
            (PROJECT / "resources/images/manifest.json").read_text(encoding="utf-8")
        )
        for index, pair in enumerate(manifest["evaluation_pairs"]):
            if (root / "STOP_REQUESTED").exists():
                status(status="stopped", stopped_at=utc_now())
                return
            verify_snapshot(root, protocol)
            status(status="searching", batch=index + 1, total_batches=72, pair_id=pair["pair_id"])
            command = [
                sys.executable,
                "-u",
                "-m",
                "src.experiments.run",
                "--config",
                str(root / "provenance/experiment.json"),
                "--team-config",
                str(root / "provenance/team.json"),
                "--out-root",
                str(root),
                "--split",
                "evaluation",
                "--pairs",
                pair["pair_id"],
                "--methods",
                "cma_legacy",
                "--seeds",
                *map(str, seeds),
                "--budget",
                str(experiment["budget"]),
                "--resume",
            ]
            print(f"[BATCH {index + 1}/72] {pair['pair_id']} seeds={seeds}", flush=True)
            subprocess.run(command, cwd=PROJECT, check=True)
            status(status="evaluating")
            evaluator.update(root, "evaluation")
            progress = build_report(root, "evaluation", len(seeds), 72, ["cma_legacy"])
            status(status="exporting_ablation", completed_searches=progress["completed_searches"])
            matched = combine(reference, root, seeds, validated)
            status(matched_complete_pairs=matched)
        status(status="complete", finished_at=utc_now())
        print(
            "[COMPLETE] Legacy supplement and paired English scoring-ablation report finished.",
            flush=True,
        )
    except Exception as error:
        status(status="failed", error_type=type(error).__name__, error_message=str(error))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
