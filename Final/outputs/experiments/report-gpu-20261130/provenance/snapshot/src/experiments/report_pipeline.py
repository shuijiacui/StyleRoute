"""Run the frozen study sequentially and maintain an English report after each batch."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import traceback

import numpy as np
import torch

from src.analysis.report_bundle import aggregate, build_report, csv_file, html_table, pair_means
from src.experiments.artifacts import read_result
from src.experiments.landscape_report import musiq_metric
from src.models.compensation import ContentGeometry
from src.project import ROOT, file_sha256, project_path, runtime_info, utc_now, write_json
from src.search.aesthetics import AestheticMetric
from src.search.landscape import UniformityMetric
from src.search.metrics import contour_f1


class FinalEvaluator:
    """Evaluate new saved outputs only; retain checksummed measurements across restarts."""

    def __init__(self):
        torch.set_num_threads(4)
        self.aesthetic = AestheticMetric("cpu")
        self.musiq, self.musiq_provenance = musiq_metric("cpu")
        self.pair_cache = None

    @torch.inference_mode()
    def measure(self, image, uniformity, content):
        return {
            "A": self.aesthetic(image),
            **uniformity(image),
            "MUSIQ": float(self.musiq(image).item()),
            "F1": contour_f1(image, content)["f1"],
        }

    def update(self, root, split):
        folder = root / "report"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "measurements.json"
        saved = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else {"runs": [], "baselines": []}
        )
        runs = {r["run_id"]: r for r in saved["runs"]}
        baselines = {r["pair_id"]: r for r in saved["baselines"]}
        manifest = json.loads((ROOT / "resources/images/manifest.json").read_text(encoding="utf-8"))
        scenes = {r["id"]: r["class_name"] for r in manifest["content_images"]}
        summary = json.loads((root / split / "summary.json").read_text(encoding="utf-8"))
        for row in summary["runs"]:
            metadata_path = project_path(row["result_metadata"])
            metadata_hash = file_sha256(metadata_path)
            if row["run_id"] in runs:
                previous = runs[row["run_id"]]
                if previous["result_metadata_sha256"] != metadata_hash:
                    raise ValueError("A previously evaluated result changed")
                if file_sha256(project_path(row["selected_tensor"])) != previous["selected_sha256"]:
                    raise ValueError("A previously evaluated tensor changed")
                continue
            image, content, metadata = read_result(row)
            artifact = project_path(row["artifact_dir"])
            baseline_path = artifact / "default.npz"
            if file_sha256(baseline_path) != metadata["baseline_sha256"]:
                raise ValueError("Baseline checksum mismatch")
            if self.pair_cache is None or self.pair_cache[0] != str(artifact):
                with np.load(project_path(row["region_artifact"]), allow_pickle=False) as data:
                    labels = data["labels"].copy()
                uniformity = UniformityMetric(ContentGeometry(content, labels))
                with np.load(baseline_path, allow_pickle=False) as data:
                    baseline = torch.from_numpy(data["image_rgb"].copy())
                baseline_scores = self.measure(baseline, uniformity, content)
                self.pair_cache = str(artifact), uniformity, baseline_scores, baseline
            _, uniformity, baseline_scores, baseline = self.pair_cache
            measured = (
                baseline_scores
                if torch.equal(image, baseline)
                else self.measure(image, uniformity, content)
            )
            trajectory = [
                json.loads(line)
                for line in project_path(row["trajectory"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            real = [r for r in trajectory if not r.get("cache_hit", False)]
            initial = real[0]
            if initial["Q"] <= 0 or initial["T"] <= 0:
                raise ValueError("A nonpositive baseline cannot be ratio-normalized")
            content_id, style_id = row["pair_id"].split("__", 1)
            common = {
                "pair_id": row["pair_id"],
                "content_id": content_id,
                "style_id": style_id,
                "scene": scenes[content_id],
            }
            output = {
                "run_id": row["run_id"],
                **common,
                "method": row["method"],
                "seed": row["seed"],
                **measured,
                "Q": row["Q"],
                "T": row["T"],
                "S": row["S"],
                "delta_A": measured["A"] - baseline_scores["A"],
                "delta_U": measured["U"] - baseline_scores["U"],
                "Q_ratio": row["Q"] / initial["Q"],
                "T_ratio": row["T"] / initial["T"],
                "delta_MUSIQ": measured["MUSIQ"] - baseline_scores["MUSIQ"],
                "delta_F1": measured["F1"] - baseline_scores["F1"],
                "fallback": bool(row["used_default"]),
                "status": row["status"],
                "elapsed_s": row["elapsed_s"],
                "candidate_count": row["candidate_count"],
                "candidate_feasible_fraction": sum(r["feasible"] for r in real) / len(real),
                "final_feasible": bool(metadata["metadata"]["feasible"]),
                "beta": row.get("beta", 0),
                "selected_sha256": metadata["selected_sha256"],
                "result_metadata_sha256": metadata_hash,
            }
            baseline_row = {
                "run_id": f"{split}/{row['pair_id']}/adain",
                **common,
                "method": "adain",
                "seed": -1,
                **baseline_scores,
                "Q": initial["Q"],
                "T": initial["T"],
                "S": 0.0,
                "delta_A": 0.0,
                "delta_U": 0.0,
                "Q_ratio": 1.0,
                "T_ratio": 1.0,
                "delta_MUSIQ": 0.0,
                "delta_F1": 0.0,
                "fallback": False,
                "status": "baseline",
                "elapsed_s": 0.0,
                "candidate_count": 1,
                "candidate_feasible_fraction": 1.0,
                "final_feasible": True,
                "beta": 0.0,
                "selected_sha256": metadata["baseline_sha256"],
                "result_metadata_sha256": "not_applicable",
            }
            if row["pair_id"] in baselines:
                previous = baselines[row["pair_id"]]
                if previous["selected_sha256"] != baseline_row["selected_sha256"]:
                    raise ValueError("Methods do not share the same baseline")
            baselines[row["pair_id"]] = baseline_row
            runs[row["run_id"]] = output
            write_json(
                path,
                {
                    "updated_at": utc_now(),
                    "aesthetic": self.aesthetic.provenance,
                    "independent": self.musiq_provenance,
                    "runs": list(runs.values()),
                    "baselines": list(baselines.values()),
                },
            )
            print(
                f"[EVALUATED] {row['run_id']} "
                f"dA={output['delta_A']:+.4f} dU={output['delta_U']:+.4f}",
                flush=True,
            )


def snapshot(root, config, seeds, with_budget, device="auto"):
    protocol_path = root / "protocol.json"
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if (
            protocol["seeds"] != seeds
            or protocol["with_budget_study"] != with_budget
            or protocol.get("requested_device", "auto") != device
        ):
            raise ValueError("Resume arguments differ from the frozen protocol")
        verify_snapshot(root, protocol)
        return protocol
    provenance = root / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    experiment = json.loads(project_path(config).read_text(encoding="utf-8"))
    experiment["seeds"] = seeds
    write_json(provenance / "experiment.json", experiment)
    team = json.loads((ROOT / "resources/configs/default.json").read_text(encoding="utf-8"))
    team["device"] = device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    search_device = "cuda" if device == "auto" and torch.cuda.is_available() else device
    if search_device == "auto":
        search_device = "cpu"
    write_json(provenance / "team.json", team)
    sources = list((ROOT / "src").rglob("*.py")) + list((ROOT / "resources/configs").glob("*.json"))
    sources += [
        ROOT / "resources/images/manifest.json",
        ROOT / "resources/images/ATTRIBUTION.md",
        ROOT / "outputs/validation/landscape/calibration.json",
    ]
    sources += list((ROOT / "resources/weights").glob("*.json"))
    hashes = {}
    for path in sources:
        relative = path.relative_to(ROOT)
        target = provenance / "snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[relative.as_posix()] = file_sha256(path)
    manifest = json.loads((ROOT / "resources/images/manifest.json").read_text(encoding="utf-8"))
    for kind in ("content_images", "style_images"):
        for entry in manifest[kind]:
            path = project_path(entry["local_path"])
            if file_sha256(path) != entry["sha256"]:
                raise ValueError(f"Input checksum mismatch: {entry['id']}")
    for path in (ROOT / "resources/weights").glob("*.pth"):
        hashes[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    write_json(provenance / "source_hashes.json", hashes)
    write_json(
        provenance / "runtime.json",
        {
            **runtime_info(search_device),
            "scope": "Search environment",
            "final_evaluation_device": "cpu",
        },
    )
    protocol = {
        "created_at": utc_now(),
        "requested_device": device,
        "search_device": search_device,
        "final_evaluation_device": "cpu",
        "main_split": "evaluation",
        "main_pairs": 72,
        "methods": experiment["methods"],
        "baseline": "Global AdaIN alpha=0.6",
        "seeds": seeds,
        "budget": experiment["budget"],
        "expected_main_searches": 72 * len(seeds) * len(experiment["methods"]),
        "with_budget_study": with_budget,
        "budget_study": {
            "split": "pilot",
            "pairs": 12,
            "method": "cma_compensated",
            "budgets": [40, 80, 160],
            "seeds": seeds,
            "role": "exploratory",
        },
        "main_statistics": (
            "Seed means within pair; stratified content-cluster bootstrap, 2000 samples"
        ),
        "case_selection": (
            "Seed 0; largest, median and least U reduction per scene; shared difference crop"
        ),
        "report_language": "English",
        "independent_metric": "MUSIQ-AVA, excluded from search",
        "timing": (
            "Sequential searches; final evaluation and figure export run between search batches"
        ),
        "source_hash_file": "provenance/source_hashes.json",
        "experiment_sha256": file_sha256(provenance / "experiment.json"),
        "team_config_sha256": file_sha256(provenance / "team.json"),
    }
    write_json(protocol_path, protocol)
    return protocol


def verify_snapshot(root, protocol):
    hashes = json.loads((root / protocol["source_hash_file"]).read_text(encoding="utf-8"))
    for relative, fingerprint in hashes.items():
        if relative.startswith("resources/weights/") and relative.endswith(".pth"):
            continue  # Large weight files are verified during model loading and initial snapshot.
        if file_sha256(ROOT / relative) != fingerprint:
            raise ValueError(f"Frozen study source changed: {relative}")
    for name, key in (
        ("experiment.json", "experiment_sha256"),
        ("team.json", "team_config_sha256"),
    ):
        if file_sha256(root / "provenance" / name) != protocol[key]:
            raise ValueError(f"Frozen configuration changed: {name}")


def budget_summary(root):
    rows = []
    for budget in (40, 80, 160):
        path = root / f"budget{budget}" / "report/measurements.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = aggregate(pair_means(data["runs"]))
        rows.extend({"budget": budget, **entry} for entry in entries)
    if not rows:
        return
    csv_file(root / "report/budget_results.csv", rows)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, title in zip(
        axes,
        ("delta_A_mean", "delta_U_mean", "elapsed_s_mean"),
        ("Mean NIMA change", "Mean nonuniformity change", "Mean search time (seconds)"),
    ):
        ax.plot([r["budget"] for r in rows], [r[key] for r in rows], marker="o", color="#328675")
        ax.set(xlabel="Candidate budget", title=title, xticks=[40, 80, 160])
        ax.grid(alpha=0.2)
    fig.suptitle("Exploratory pilot budget study; separate timed searches")
    from src.analysis.report_bundle import save_figure

    save_figure(fig, root / "report/figures", "budget_comparison")
    columns = [
        ("budget", "Candidate budget"),
        ("pair_count", "Available pairs"),
        ("delta_A_mean", "NIMA change"),
        ("delta_U_mean", "Nonuniformity change"),
        ("delta_MUSIQ_mean", "MUSIQ change"),
        ("elapsed_s_mean", "Search time (s)"),
        ("fallback_mean", "Fallback rate"),
    ]
    section = (
        "<!-- budget study start --><h2>Exploratory pilot budget study</h2>"
        "<p>Separate timed searches at budgets 40, 80 and 160; 12 pilot pairs and three seeds. "
        "In-progress budget groups may have different coverage.</p>"
        + html_table(rows, columns)
        + "<img src='figures/budget_comparison.png' alt='Pilot quality and runtime by budget'>"
        "<p>Detailed reports: <a href='../budget40/report/index.html'>Budget 40</a>, "
        "<a href='../budget80/report/index.html'>Budget 80</a>, "
        "<a href='../budget160/report/index.html'>Budget 160</a>.</p><!-- budget study end -->"
    )
    page = root / "report/index.html"
    text = re.sub(
        r"<!-- budget study start -->.*?<!-- budget study end -->",
        "",
        page.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    temporary = page.with_name("budget-update.html")
    temporary.write_text(text.replace("</html>", section + "</html>"), encoding="utf-8")
    temporary.replace(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--config", default="resources/configs/landscape_experiment.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--with-budget-study", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    root = project_path(args.out_root).resolve()
    root.relative_to(ROOT)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "status.json"
    state = {"status": "starting", "pid": os.getpid(), "started_at": utc_now()}

    def status(**values):
        state.update(values, updated_at=utc_now())
        write_json(state_path, state)

    try:
        torch.set_num_threads(4)
        protocol = snapshot(root, args.config, args.seeds, args.with_budget_study, args.device)
        manifest = json.loads((ROOT / "resources/images/manifest.json").read_text(encoding="utf-8"))
        methods = protocol["methods"]
        build_report(root, "evaluation", len(args.seeds), 72, methods)
        status(
            status="initializing_evaluators",
            expected_main_searches=protocol["expected_main_searches"],
        )
        evaluator = FinalEvaluator()
        tasks = [
            (root, "evaluation", pair["pair_id"], seed, protocol["budget"], methods, 72)
            for pair in manifest["evaluation_pairs"]
            for seed in args.seeds
        ]
        if args.with_budget_study:
            tasks.extend(
                (
                    root / f"budget{budget}",
                    "pilot",
                    pair["pair_id"],
                    seed,
                    budget,
                    ["cma_compensated"],
                    12,
                )
                for budget in (40, 80, 160)
                for pair in manifest["pilot_pairs"]
                for seed in args.seeds
            )
        for index, (
            destination,
            split,
            pair_id,
            seed,
            budget,
            selected_methods,
            pair_count,
        ) in enumerate(tasks):
            if (root / "STOP_REQUESTED").exists():
                status(status="stopped", stopped_at=utc_now(), reason="STOP_REQUESTED file")
                return
            verify_snapshot(root, protocol)
            status(
                status="searching",
                batch=index + 1,
                total_batches=len(tasks),
                split=split,
                pair_id=pair_id,
                seed=seed,
                budget=budget,
                methods=selected_methods,
            )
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
                str(destination),
                "--split",
                split,
                "--pairs",
                pair_id,
                "--seeds",
                str(seed),
                "--budget",
                str(budget),
                "--methods",
                *selected_methods,
                "--resume",
            ]
            print(
                f"[BATCH {index + 1}/{len(tasks)}] {split} {pair_id} seed={seed} budget={budget}",
                flush=True,
            )
            subprocess.run(command, cwd=ROOT, check=True)
            status(status="evaluating")
            evaluator.update(destination, split)
            status(status="exporting_report")
            progress = build_report(
                destination, split, len(args.seeds), pair_count, selected_methods
            )
            if destination == root:
                status(completed_main_searches=progress["completed_searches"])
            else:
                budget_summary(root)
        status(status="complete", finished_at=utc_now())
        print(
            "[COMPLETE] Main study, final evaluation and all scheduled reports finished.",
            flush=True,
        )
    except Exception as error:
        status(
            status="failed",
            error_type=type(error).__name__,
            error_message=str(error),
            failed_at=utc_now(),
        )
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
