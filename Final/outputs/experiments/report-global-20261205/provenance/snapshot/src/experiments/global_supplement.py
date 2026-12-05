"""Run global-alpha CMA with frozen landscape scoring; reuse prior regional outputs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback

import numpy as np
import torch

from src.analysis.report_bundle import build_report, html_table, pair_means, paired_differences
from src.experiments.report_pipeline import FinalEvaluator, snapshot, verify_snapshot
from src.project import ROOT, file_sha256, project_path, utc_now, write_json

METHOD = "cma_global_landscape"
CHANGED_REFERENCE_FILES = {
    "src/search/cma_search.py",
    "src/experiments/run.py",
    "src/analysis/report_bundle.py",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_reference(reference):
    """Require unchanged shared code/weights and record the three extension files."""
    changes = {}
    for relative, fingerprint in read(reference / "provenance/source_hashes.json").items():
        current = file_sha256(ROOT / relative)
        if current != fingerprint:
            if relative not in CHANGED_REFERENCE_FILES:
                raise ValueError(f"Shared reference implementation changed: {relative}")
            changes[relative] = {"reference_sha256": fingerprint, "current_sha256": current}
    return changes


def verify_pair(before, after):
    """Compare actual arrays, settings and model identity, not ZIP timestamps."""
    left, right = (
        read(project_path(before["result_metadata"])),
        read(project_path(after["result_metadata"])),
    )
    if left["evaluator_fingerprint"] != right["evaluator_fingerprint"]:
        raise ValueError("Evaluator fingerprint mismatch")
    for key in ("budget", "seed", "sigma", "scoring", "landscape", "calibration"):
        if left["search_config"][key] != right["search_config"][key]:
            raise ValueError(f"Search setting mismatch: {key}")
    for filename in ("config.json", "input_manifest.json"):
        if read(project_path(before["artifact_dir"]) / filename) != read(
            project_path(after["artifact_dir"]) / filename
        ):
            raise ValueError(f"Pair configuration mismatch: {filename}")
    for filename in ("default.npz", "regions.npz"):
        with np.load(project_path(before["artifact_dir"]) / filename) as a:
            with np.load(project_path(after["artifact_dir"]) / filename) as b:
                if set(a.files) != set(b.files) or any(
                    not np.array_equal(a[key], b[key]) for key in a.files
                ):
                    raise ValueError(f"Pair array mismatch: {filename}")


def combine(reference, root, seeds):
    old, new = read(reference / "evaluation/summary.json"), read(root / "evaluation/summary.json")
    old_cache, new_cache = (
        read(reference / "report/measurements.json"),
        read(root / "report/measurements.json"),
    )
    lookup = {(r["pair_id"], r["seed"]): r for r in old["runs"] if r["method"] == "cma_landscape"}
    seed_sets = {}
    for row in new["runs"]:
        seed_sets.setdefault(row["pair_id"], set()).add(row["seed"])
        verify_pair(lookup[row["pair_id"], row["seed"]], row)
    complete = {pair for pair, found in seed_sets.items() if found == set(seeds)}
    raw = [r for r in old["runs"] + new["runs"] if r["pair_id"] in complete]
    measured = [r for r in old_cache["runs"] + new_cache["runs"] if r["pair_id"] in complete]
    baselines = [r for r in old_cache["baselines"] if r["pair_id"] in complete]
    combined = root / "combined"
    methods = read(reference / "protocol.json")["methods"] + [METHOD]
    write_json(
        combined / "protocol.json",
        {
            "search_device": "cuda",
            "final_evaluation_device": "cpu",
            "methods": methods,
            "seeds": seeds,
            "reference_root": str(reference),
            "scope": "Complete matched pairs only; existing regional results reused.",
        },
    )
    write_json(combined / "evaluation/summary.json", {**old, "runs": raw})
    write_json(
        combined / "report/measurements.json",
        {
            **old_cache,
            "runs": measured,
            "baselines": baselines,
            "updated_at": utc_now(),
        },
    )
    progress = build_report(combined, "evaluation", len(seeds), 72, methods)
    contrasts = [
        r
        for r in paired_differences(pair_means(measured), len(seeds))
        if r["reference"] == METHOD and r["target"] == "cma_landscape"
    ]
    section = (
        "<h2>Global versus regional alpha control</h2>"
        "<p>Differences are CMA-Landscape minus CMA-Global-Landscape. "
        "Both use the same landscape objective, scoring masks, style constraint, "
        "fallback threshold, baseline, warmup alphas, sigma and 80-candidate budget. "
        "Compensation is disabled in both. Global CMA searches one scalar alpha in [0,1] "
        "and generates through render_global; regional CMA searches one alpha per region. "
        "Scoring retains the identical fixed content masks, so the evaluation function "
        "does not change when alpha parameters are tied. CMA population size follows "
        "the existing dimension-dependent rule. This is a finite-budget comparison "
        "of parameterizations, not proof of a global optimum or universal necessity. "
        "Positive NIMA/MUSIQ and negative U differences favor regional control.</p>"
        + html_table(
            contrasts,
            [
                ("metric", "Metric"),
                ("paired_count", "Matched pairs"),
                ("mean_difference", "Regional minus global"),
                ("ci_low", "95% CI lower"),
                ("ci_high", "95% CI upper"),
            ],
        )
    )
    page = combined / "report/index.html"
    page.write_text(
        page.read_text(encoding="utf-8").replace("</html>", section + "</html>"), encoding="utf-8"
    )
    return progress, len(complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="outputs/experiments/report-gpu-20261130")
    parser.add_argument("--out-root", default="outputs/experiments/report-global-20261205")
    args = parser.parse_args()
    reference, root = project_path(args.reference).resolve(), project_path(args.out_root).resolve()
    root.relative_to(ROOT)
    if root == reference or root.is_relative_to(reference):
        raise ValueError("Use an independent output root")
    root.mkdir(parents=True, exist_ok=True)
    state = {"status": "starting", "pid": os.getpid(), "started_at": utc_now()}

    def status(**values):
        state.update(values, updated_at=utc_now())
        write_json(root / "status.json", state)

    try:
        torch.set_num_threads(4)
        changes = verify_reference(reference)
        reference_protocol = read(reference / "protocol.json")
        seeds = reference_protocol["seeds"]
        experiment = read(reference / "provenance/experiment.json")
        experiment["methods"] = [METHOD]
        config = root / "global_configuration.json"
        if config.exists() and read(config) != experiment:
            raise ValueError("Supplement configuration changed")
        write_json(config, experiment)
        protocol = snapshot(root, config, seeds, False, "cuda")
        if read(root / "provenance/team.json") != read(reference / "provenance/team.json"):
            raise ValueError("Team configuration differs from reference")
        write_json(
            root / "supplement_protocol.json",
            {
                "reference_root": str(reference),
                "methods": [METHOD],
                "seeds": seeds,
                "budget": experiment["budget"],
                "expected_searches": protocol["expected_main_searches"],
                "extension_files": changes,
                "parameterization": "one shared alpha; beta=0",
                "comparison": "CMA-Landscape minus CMA-Global-Landscape; matched seed means",
                "scoring_support": "Identical frozen content-adaptive masks for both methods",
            },
        )
        status(
            status="initializing_evaluators", expected_searches=protocol["expected_main_searches"]
        )
        evaluator = FinalEvaluator()
        pairs = read(ROOT / "resources/images/manifest.json")["evaluation_pairs"]
        for index, pair in enumerate(pairs):
            if (root / "STOP_REQUESTED").exists():
                status(status="stopped", reason="STOP_REQUESTED")
                return
            verify_snapshot(root, protocol)
            pair_id = pair["pair_id"]
            status(status="searching", pair_id=pair_id, batch=index + 1, total_batches=len(pairs))
            subprocess.run(
                [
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
                    pair_id,
                    "--seeds",
                    *map(str, seeds),
                    "--methods",
                    METHOD,
                    "--resume",
                ],
                cwd=ROOT,
                check=True,
            )
            status(status="evaluating")
            evaluator.update(root, "evaluation")
            status(status="exporting_report")
            progress, count = combine(reference, root, seeds)
            completed = len(read(root / "evaluation/summary.json")["runs"])
            status(completed_searches=completed, matched_pairs=count)
            print(
                f"[GLOBAL] {completed}/{protocol['expected_main_searches']} searches; "
                f"{count}/72 pairs",
                flush=True,
            )
        if not progress["complete"] or count != 72:
            raise ValueError("Incomplete final paired report")
        status(status="complete", finished_at=utc_now())
    except Exception as error:
        status(status="failed", error_type=type(error).__name__, error_message=str(error))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
