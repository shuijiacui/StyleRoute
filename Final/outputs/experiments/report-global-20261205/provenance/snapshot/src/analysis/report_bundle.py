"""Export English report tables, scientific figures and exact-image comparisons."""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

from src.project import project_path, utc_now, write_json  # noqa: E402

NAMES = {
    "adain": "AdaIN",
    "risk": "Risk",
    "cma_legacy": "CMA-Legacy",
    "cma_global_landscape": "CMA-Global-Landscape",
    "cma_landscape": "CMA-Landscape",
    "cma_compensated": "CMA-Compensated",
}
COLORS = {
    "adain": "#87919a",
    "risk": "#c07642",
    "cma_legacy": "#985b9c",
    "cma_global_landscape": "#aa8c38",
    "cma_landscape": "#397baa",
    "cma_compensated": "#328675",
}
METRICS = ("delta_A", "delta_U", "Q_ratio", "T_ratio", "delta_MUSIQ", "delta_F1")
LABELS = (
    "NIMA change (higher is better)",
    "Nonuniformity change (lower is better)",
    "Structure error / baseline (lower is better)",
    "Style error / baseline (limit: 1.05)",
    "MUSIQ-AVA change (higher is better)",
    "Contour F1 change (higher is better)",
)


def csv_file(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pair_means(records):
    """Average seeds within each pair; never select the best seed."""
    grouped = defaultdict(list)
    for row in records:
        grouped[row["method"], row["pair_id"]].append(row)
    result = []
    for (method, pair_id), rows in sorted(grouped.items()):
        item = {k: rows[0][k] for k in ("scene", "content_id", "style_id")}
        item.update(method=method, pair_id=pair_id, seed_count=len(rows))
        for key in METRICS + (
            "A",
            "U",
            "Q",
            "T",
            "MUSIQ",
            "F1",
            "fallback",
            "elapsed_s",
            "candidate_count",
            "candidate_feasible_fraction",
            "final_feasible",
            "beta",
            "S",
        ):
            item[key] = float(np.mean([row[key] for row in rows]))
        for key in METRICS:
            item[key + "_seed_std"] = (
                float(np.std([row[key] for row in rows], ddof=1)) if len(rows) > 1 else None
            )
        result.append(item)
    return result


def clustered_interval(rows, key, repeats=2000):
    """Stratified content-cluster bootstrap; all styles of a sampled content stay together."""
    scenes = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scenes[row["scene"]][row["content_id"]].append(row[key])
    if sum(len(contents) for contents in scenes.values()) < 2:
        return None, None
    rng = np.random.default_rng(20261130)
    totals, counts = np.zeros(repeats), np.zeros(repeats)
    for contents in scenes.values():
        values = list(contents.values())
        sums = np.array([sum(v) for v in values])
        sizes = np.array([len(v) for v in values])
        choices = rng.integers(0, len(values), size=(repeats, len(values)))
        totals += sums[choices].sum(axis=1)
        counts += sizes[choices].sum(axis=1)
    return tuple(float(v) for v in np.quantile(totals / counts, [0.025, 0.975]))


def aggregate(rows, group_keys=("method",)):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in group_keys)].append(row)
    output = []
    for group, items in sorted(grouped.items()):
        result = dict(zip(group_keys, group))
        result["pair_count"] = len(items)
        for key in METRICS:
            result[key + "_mean"] = float(np.mean([r[key] for r in items]))
            result[key + "_median"] = float(np.median([r[key] for r in items]))
            low, high = clustered_interval(items, key)
            result[key + "_ci_low"], result[key + "_ci_high"] = low, high
        for key in (
            "A",
            "U",
            "Q",
            "T",
            "MUSIQ",
            "F1",
            "S",
            "elapsed_s",
            "fallback",
            "candidate_count",
            "candidate_feasible_fraction",
            "final_feasible",
            "beta",
        ):
            result[key + "_mean"] = float(np.mean([r[key] for r in items]))
        output.append(result)
    return output


def paired_differences(rows, expected_seeds):
    lookup = {(r["method"], r["pair_id"]): r for r in rows}
    comparisons = [(m, "adain") for m in NAMES if m != "adain"]
    comparisons.append(("cma_compensated", "cma_landscape"))
    comparisons.append(("cma_landscape", "cma_global_landscape"))
    output = []
    for target, reference in comparisons:
        differences = []
        for (method, pair_id), row in lookup.items():
            other = lookup.get((reference, pair_id))
            if method != target or other is None or row["seed_count"] != expected_seeds:
                continue
            if reference != "adain" and other["seed_count"] != expected_seeds:
                continue
            differences.append(
                {
                    "scene": row["scene"],
                    "content_id": row["content_id"],
                    **{k: row[k] - other[k] for k in METRICS},
                }
            )
        if not differences:
            continue
        for key in METRICS:
            low, high = clustered_interval(differences, key)
            output.append(
                {
                    "target": target,
                    "reference": reference,
                    "metric": key,
                    "paired_count": len(differences),
                    "mean_difference": float(np.mean([r[key] for r in differences])),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return output


def archive_improvements(trajectory, budget):
    """Raw feasible archive improvement, valid for negative as well as positive J."""
    records = [r for r in trajectory if not r.get("cache_hit", False)]
    first = records[0]["J"]
    best, cursor, curve = first, 0, []
    for count in range(1, budget + 1):
        while cursor < len(records) and records[cursor]["evaluation_index"] <= count:
            if records[cursor]["feasible"]:
                best = min(best, records[cursor]["J"])
            cursor += 1
        curve.append(first - best)
    return curve


def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def charts(report, pairs, measurements, run_rows, budget):
    folder = report / "figures"
    folder.mkdir(exist_ok=True)
    methods = [m for m in NAMES if any(r["method"] == m for r in pairs)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, metric, label in zip(axes.flat, METRICS, LABELS):
        data = [[r[metric] for r in pairs if r["method"] == m] for m in methods]
        boxes = ax.boxplot(data, tick_labels=[NAMES[m] for m in methods], patch_artist=True)
        for box, method in zip(boxes["boxes"], methods):
            box.set_facecolor(COLORS[method])
            box.set_alpha(0.65)
        ax.axhline(1 if metric.endswith("_ratio") else 0, color="gray", ls="--", lw=0.8)
        if metric == "T_ratio":
            ax.axhline(1.05, color="#b44d43", ls=":", lw=1)
        ax.set_title(label)
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Output quality: pair-level means across available seeds")
    save_figure(fig, folder, "quality_distributions")

    searched = [m for m in methods if m != "adain"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(
        axes,
        ("elapsed_s", "fallback", "candidate_feasible_fraction"),
        (
            "Mean search wall time (seconds)",
            "Fallback rate",
            "Feasible candidate fraction",
        ),
    ):
        vals = [np.mean([r[key] for r in measurements if r["method"] == m]) for m in searched]
        axes_list = ax.bar([NAMES[m] for m in searched], vals, color=[COLORS[m] for m in searched])
        ax.bar_label(axes_list, fmt="%.3f", padding=3, fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=25)
        if key != "elapsed_s":
            ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.2)
    save_figure(fig, folder, "reliability_and_cost")

    curve_groups = defaultdict(lambda: defaultdict(list))
    for row in run_rows:
        trajectory = [
            json.loads(line)
            for line in project_path(row["trajectory"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        curve_groups[row["method"]][row["pair_id"]].append(archive_improvements(trajectory, budget))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method, content in curve_groups.items():
        matrix = np.array([np.mean(v, axis=0) for v in content.values()])
        ax = axes[0 if method in ("risk", "cma_legacy") else 1]
        mean = matrix.mean(axis=0)
        ax.plot(range(1, budget + 1), mean, label=NAMES[method], color=COLORS[method])
    for ax, title in zip(axes, ("Legacy objective", "Landscape objective")):
        ax.set(
            title=title, xlabel="Real candidate evaluations", ylabel="J(baseline) - best feasible J"
        )
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend()
    fig.suptitle("Feasible archive improvement; objective scales differ between panels")
    fig.text(
        0.5,
        -0.02,
        "Early-stopped runs retain their final archive value; no extra evaluations.",
        ha="center",
        fontsize=9,
    )
    save_figure(fig, folder, "search_curves")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for method in searched:
        entries = [r for r in pairs if r["method"] == method]
        axes[0].scatter(
            [r["delta_A"] for r in entries],
            [r["delta_U"] for r in entries],
            label=NAMES[method],
            color=COLORS[method],
            alpha=0.65,
            s=24,
        )
    axes[0].set(xlabel="NIMA change", ylabel="Nonuniformity change", title="Quality trade-offs")
    if searched:
        axes[0].legend(fontsize=8)
    for scene in ("beach", "mountain", "downtown"):
        entries = [
            r for r in measurements if r["method"] == "cma_compensated" and r["scene"] == scene
        ]
        if entries:
            axes[1].scatter(
                [r["beta"] for r in entries],
                [r["delta_U"] for r in entries],
                label={"beach": "Coast", "mountain": "Mountain", "downtown": "Urban"}[scene],
                alpha=0.65,
                s=24,
            )
    axes[1].set(
        xlabel="Shared compensation strength beta",
        ylabel="Nonuniformity change",
        title="Compensation diagnostics (individual runs)",
    )
    if axes[1].collections:
        axes[1].legend(fontsize=8)
    for ax in axes:
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.grid(alpha=0.2)
    save_figure(fig, folder, "quality_tradeoffs")

    for group, title in (("scene", "Scene"), ("style_id", "Style reference")):
        groups = sorted({r[group] for r in pairs})
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, metric in zip(axes, ("delta_A", "delta_U", "delta_MUSIQ")):
            matrix = np.full((len(searched), len(groups)), np.nan)
            for i, method in enumerate(searched):
                for j, value in enumerate(groups):
                    entries = [
                        r[metric] for r in pairs if r["method"] == method and r[group] == value
                    ]
                    if entries:
                        matrix[i, j] = np.mean(entries)
            finite = matrix[np.isfinite(matrix)]
            limit = max(float(np.abs(finite).max()) if finite.size else 0, 0.01)
            ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
            for i in range(len(searched)):
                for j in range(len(groups)):
                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:+.3f}" if np.isfinite(matrix[i, j]) else "Pending",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
            ax.set_xticks(range(len(groups)), groups, rotation=25)
            ax.set_yticks(range(len(searched)), [NAMES[m] for m in searched])
            ax.set_title(metric.replace("delta_", "Change in "))
            ax.set_xlabel(title)
        save_figure(fig, folder, f"{group}_comparison")


def comparison_images(report, run_rows, measurements):
    """Use saved outputs, seed zero and deterministic U-based selection; no generated mockups."""
    output = report / "comparisons"
    output.mkdir(exist_ok=True)
    lookup = {(r["pair_id"], r["method"], r["seed"]): r for r in run_rows}
    candidates = [r for r in measurements if r["method"] == "cma_compensated" and r["seed"] == 0]
    methods = [m for m in NAMES if any(r["method"] == m for r in run_rows)]
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = (
        ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
    )
    index = []
    for scene in sorted({r["scene"] for r in candidates}):
        entries = sorted(
            [r for r in candidates if r["scene"] == scene],
            key=lambda r: (r["delta_U"], r["pair_id"]),
        )
        seen = set()
        for role, selected in (
            ("largest_U_reduction", entries[0]),
            ("median_U_change", entries[len(entries) // 2]),
            ("least_U_reduction", entries[-1]),
        ):
            pair_id = selected["pair_id"]
            if pair_id in seen or any((pair_id, method, 0) not in lookup for method in methods):
                continue
            seen.add(pair_id)
            row = lookup[pair_id, "cma_compensated", 0]
            artifacts = project_path(row["artifact_dir"])
            paths = [
                artifacts / "content_processed.png",
                artifacts / "inputs/style.png",
                artifacts / "default.png",
            ] + [
                project_path(lookup[pair_id, m, 0]["selected_tensor"]).with_suffix(".png")
                for m in methods
            ]
            labels = ["Content", "Style reference", "AdaIN (alpha = 0.6)"] + [
                NAMES[m] for m in methods
            ]
            images = []
            for path in paths:
                with Image.open(path) as opened:
                    images.append(opened.convert("RGB"))
            base = np.asarray(images[2], dtype=float)
            target = np.asarray(images[3 + methods.index("cma_compensated")], dtype=float)
            difference = np.abs(target - base).mean(axis=2)
            from scipy.ndimage import uniform_filter

            cy, cx = np.unravel_index(uniform_filter(difference, 128).argmax(), difference.shape)
            left, top = (
                int(np.clip(cx - 64, 0, base.shape[1] - 128)),
                int(np.clip(cy - 64, 0, base.shape[0] - 128)),
            )
            box = (left, top, left + 128, top + 128)
            canvas = Image.new("RGB", (256 * len(images), 610), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (10, 5), f"{pair_id} | {role.replace('_', ' ')} | seed 0", font=font, fill="black"
            )
            for i, (image, label) in enumerate(zip(images, labels)):
                draw.text((i * 256 + 5, 35), label, font=font, fill="black")
                canvas.paste(ImageOps.pad(image, (250, 250), color="white"), (i * 256 + 3, 65))
                if i != 1:
                    canvas.paste(
                        image.crop(box).resize((250, 250), Image.Resampling.LANCZOS),
                        (i * 256 + 3, 345),
                    )
            draw.text(
                (10, 320),
                "Shared largest-change crop; pixel difference is not a quality score.",
                font=font,
                fill="black",
            )
            name = f"{scene}_{role}.png"
            canvas.save(output / name)
            index.append(
                {
                    "scene": scene,
                    "role": role,
                    "pair_id": pair_id,
                    "seed": 0,
                    "crop_box": list(box),
                    "file": f"comparisons/{name}",
                }
            )
    write_json(output / "selection.json", index)
    return index


def html_table(rows, columns):
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if key == "method":
                value = NAMES.get(value, value)
            elif isinstance(value, float):
                value = f"{value:.4f}"
            cells.append(f"<td>{html.escape(str(value) if value is not None else 'Pending')}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return "<table><tr>" + head + "</tr>" + "".join(body) + "</table>"


def build_report(root, split="evaluation", expected_seeds=3, expected_pairs=72, methods=None):
    root = project_path(root)
    report = root / "report"
    report.mkdir(parents=True, exist_ok=True)
    methods = methods or ["risk", "cma_landscape", "cma_compensated"]
    summary_path = root / split / "summary.json"
    raw = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {"runs": []}
    )
    cache_path = report / "measurements.json"
    cache = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {"runs": [], "baselines": []}
    )
    measurements = cache["runs"]
    all_rows = measurements + cache["baselines"]
    pairs = pair_means(all_rows)
    tables = aggregate(pairs)
    planned = expected_pairs * expected_seeds * len(methods)
    progress = {
        "updated_at": utc_now(),
        "split": split,
        "expected_searches": planned,
        "completed_searches": len(raw["runs"]),
        "evaluated_searches": len(measurements),
        "expected_pairs": expected_pairs,
        "available_pairs": len(cache["baselines"]),
        "expected_seeds": expected_seeds,
        "complete": len(raw["runs"]) == planned and len(measurements) == planned,
    }
    write_json(report / "progress.json", progress)
    csv_file(report / "run_metrics.csv", all_rows)
    csv_file(report / "pair_metrics.csv", pairs)
    csv_file(report / "overall_results.csv", tables)
    csv_file(report / "scene_results.csv", aggregate(pairs, ("scene", "method")))
    csv_file(report / "style_results.csv", aggregate(pairs, ("style_id", "method")))
    csv_file(report / "paired_ablations.csv", paired_differences(pairs, expected_seeds))
    rates = []
    for method in methods:
        entries = [r for r in measurements if r["method"] == method]
        if not entries:
            continue
        item = {"method": method, "run_count": len(entries)}
        for key, direction in (("delta_A", 1), ("delta_U", -1), ("delta_MUSIQ", 1)):
            vals = np.array([r[key] for r in entries]) * direction
            item[key + "_improved_rate"] = float(np.mean(vals > 0.01))
            item[key + "_degraded_rate"] = float(np.mean(vals < -0.01))
            item[key + "_unchanged_rate"] = float(np.mean(np.abs(vals) <= 0.01))
        for key in (
            "fallback",
            "final_feasible",
            "elapsed_s",
            "candidate_count",
            "candidate_feasible_fraction",
        ):
            item[key + "_mean"] = float(np.mean([r[key] for r in entries]))
        rates.append(item)
    csv_file(report / "reliability_and_cost.csv", rates)
    budgets = {
        json.loads(project_path(row["result_metadata"]).read_text(encoding="utf-8"))[
            "search_config"
        ]["budget"]
        for row in raw["runs"]
    }
    if len(budgets) > 1:
        raise ValueError("Different search budgets must use separate report roots")
    budget = next(iter(budgets)) if budgets else raw.get("experiment", {}).get("budget", 80)
    selections = []
    if measurements:
        charts(report, pairs, measurements, raw["runs"], budget)
        selections = comparison_images(report, raw["runs"], measurements)
    figures = sorted((report / "figures").glob("*.png")) if (report / "figures").exists() else []
    state = "COMPLETE" if progress["complete"] else "PRELIMINARY - EXPERIMENT IN PROGRESS"
    protocol_path = root / "protocol.json"
    protocol = (
        json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else {}
    )
    backend = html.escape(protocol.get("search_device", "Recorded in run artifacts"))
    final_backend = html.escape(protocol.get("final_evaluation_device", "cpu"))
    content = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>StyleRoute experiment report</title>",  # noqa: E501 - inline HTML template
        "<style>body{font:16px Arial,sans-serif;max-width:1250px;margin:35px auto;padding:0 20px;color:#24313a}table{border-collapse:collapse;margin:20px 0;width:100%}td,th{padding:9px;border:1px solid #ccd4db;text-align:right}th:first-child,td:first-child{text-align:left}img{max-width:100%;margin:15px 0}code{background:#eef2f4;padding:2px 5px}.status{padding:16px;background:#eaf2f6}</style>",  # noqa: E501 - inline HTML template
        "<h1>StyleRoute: Regional Style Transfer Experiments</h1>",
        f"<p class='status'><b>{state}</b><br>Completed searches: {progress['completed_searches']} / {planned}; evaluated outputs: {len(measurements)}. Updated: {progress['updated_at']}.</p>",  # noqa: E501 - inline HTML template
        "<h2>Protocol</h2>",
        f"<p>Search backend: <b>{backend}</b>. Independent final evaluation backend: <b>{final_backend}</b>. CPU and GPU experiment roots are analyzed separately.</p>",  # noqa: E501 - inline HTML template
        f"<p>Split: {split}; planned pairs: {expected_pairs}; seeds per pair: {expected_seeds}. Search methods: {', '.join(NAMES[m] for m in methods)}. The shared baseline is global AdaIN at alpha 0.6. Content: 512 x 512; style reference: long side 512; FP32. Maximum search budget: {budget} real candidate evaluations, including baseline and warmup.</p>",  # noqa: E501 - inline HTML template
        "<p>All final outputs are re-evaluated with common NIMA, nonuniformity, MUSIQ-AVA and contour metrics. MUSIQ is excluded from search. NIMA and MUSIQ both use AVA data; these proxies do not establish human preference. Style feasibility: T &lt;= 1.05 T0. Objective J is not compared between legacy and landscape scoring.</p>",  # noqa: E501 - inline HTML template
        "<h2>Overall quantitative results</h2>",
        "<p>Seeds are averaged within each pair before overall aggregation. Baseline rows occur once per pair. In-progress tables contain available data only; missing outputs are never replaced by zero. Confidence intervals in the CSV tables use 2,000 stratified content-cluster bootstrap samples, preserving shared styles. Intervals with fewer than two content clusters are unavailable. Pair-level results from partially completed contents are preliminary.</p>",  # noqa: E501 - inline HTML template
        html_table(
            tables,
            [
                ("method", "Method"),
                ("pair_count", "Pairs"),
                ("delta_A_mean", "NIMA change"),
                ("delta_U_mean", "U change"),
                ("Q_ratio_mean", "Q / Q0"),
                ("T_ratio_mean", "T / T0"),
                ("delta_MUSIQ_mean", "MUSIQ change"),
                ("delta_F1_mean", "Contour F1 change"),
            ],
        ),
        "<h2>Reliability and computational cost</h2>",
        "<p>Improvement/decline thresholds are 0.01 score units; they are reporting conventions, not perceptual thresholds. Fallback uses each method's own objective and threshold, so it is not a common quality success criterion. Fallback outputs remain in all quality summaries. Search wall time excludes pipeline initialization, disk export and final independent evaluation; runtime metadata records CPU/GPU details.</p>",  # noqa: E501 - inline HTML template
        html_table(
            rates,
            [
                ("method", "Method"),
                ("run_count", "Runs"),
                ("fallback_mean", "Fallback rate"),
                ("final_feasible_mean", "Final feasible rate"),
                ("elapsed_s_mean", "Search time (s)"),
                ("candidate_count_mean", "Candidate evaluations"),
            ],
        ),
        "<h2>Ablation interpretation</h2><p>AdaIN versus the full method measures total benefit. CMA-Landscape versus CMA-Compensated measures adding local compensation and joint optimization of one shared beta, including the extra dimension and warmup candidates. Risk differs in both search space and objective; it is a historical-system baseline, not an isolated search-algorithm ablation. Optional CMA-Legacy additionally differs from CMA-Landscape in objective terms and fallback threshold. Paired contrasts include only pairs with all planned seeds for both searched methods.</p>",  # noqa: E501 - inline HTML template
        "<h2>Figures</h2>",
    ]
    for figure in figures:
        content.append(
            f"<figure><img src='figures/{figure.name}' alt='{figure.stem.replace('_', ' ')}'><figcaption>{figure.stem.replace('_', ' ').title()} (PNG and vector PDF available)</figcaption></figure>"  # noqa: E501 - inline HTML template
        )
    content.append(
        "<h2>Exact saved-image comparisons</h2><p>Seed zero only. For each scene, cases are selected by largest reduction, median change and least reduction in U. These labels do not assert overall perceptual quality. All methods use identical crop coordinates, selected by largest pixel change from the AdaIN baseline. Duplicate cases are omitted. Selection and crop coordinates are stored in comparisons/selection.json.</p>"  # noqa: E501 - inline HTML template
    )
    for entry in selections:
        content.append(f"<img src='{entry['file']}' alt='{entry['scene']} {entry['role']}'>")
    content.append(
        "<h2>Limitations</h2><p>The curated dataset is small and non-random. Pilot and evaluation share four style references; unseen-style generalization is not tested. Urban scenes contain more low-light examples. SLIC regions need not be semantic. Lower nonuniformity may suppress desired artistic texture. Finite-budget heuristic optimization cannot guarantee a global optimum. Final feasibility is checked separately from the fraction of feasible search candidates.</p><h2>Reproducibility</h2><p>See protocol.json and provenance/ for frozen configurations, source snapshots and SHA256 hashes. Per-run FP32 outputs, PNGs, trajectories, region artifacts and metadata are under the experiment split directory. Tables use UTF-8 CSV. All report text, annotations, legends and axes are English.</p></html>"  # noqa: E501 - inline HTML template
    )
    temporary = report / "index.tmp.html"
    temporary.write_text("\n".join(content), encoding="utf-8")
    temporary.replace(report / "index.html")
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--expected-seeds", type=int, default=3)
    parser.add_argument("--expected-pairs", type=int, default=72)
    parser.add_argument(
        "--methods", nargs="+", default=["risk", "cma_landscape", "cma_compensated"]
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build_report(
                args.root, args.split, args.expected_seeds, args.expected_pairs, args.methods
            )
        )
    )


if __name__ == "__main__":
    main()
