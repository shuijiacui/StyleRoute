"""Combine finished studies without rerunning searches or rewriting source results."""

from __future__ import annotations

import html
import json
import math
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

import numpy as np

from src.analysis.report_bundle import (
    METRICS, NAMES, aggregate, charts, clustered_interval, comparison_images, pair_means,
    paired_differences, save_figure,
)
from src.experiments.global_supplement import verify_pair, verify_reference
from src.experiments.report_pipeline import verify_snapshot
from src.project import file_sha256, project_path, utc_now, write_json

OUT = Path(__file__).resolve().parent
ROOTS = [PROJECT / 'outputs/experiments' / name for name in (
    'report-gpu-20261130', 'report-legacy-20261130', 'report-global-20261205',
)]
ORDER = ['adain', 'risk', 'cma_legacy', 'cma_global_landscape', 'cma_landscape', 'cma_compensated']
METHODS = ORDER[1:]
SCENES = {'beach': '海岸', 'mountain': '山地', 'downtown': '城市'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def table(headers, rows):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(cell, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(cell, row)) + ' |' for row in rows])


def signed(value):
    return f'{value:+.4f}'


def interval(row):
    return f"{row['mean_difference']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]"


def paired_contrast(measurements, target, reference):
    means = {(r['method'], r['pair_id']): r for r in pair_means(measurements)}
    differences = []
    for (method, pair_id), row in means.items():
        if method != target:
            continue
        other = means[reference, pair_id]
        assert row['seed_count'] == other['seed_count'] == 3
        differences.append({
            'pair_id': pair_id, 'scene': row['scene'], 'content_id': row['content_id'],
            **{k: row[k] - other[k] for k in (*METRICS, 'elapsed_s', 'fallback', 'S')},
        })
    output = []
    for key in (*METRICS, 'elapsed_s', 'fallback', 'S'):
        low, high = clustered_interval(differences, key)
        output.append({'target': target, 'reference': reference, 'metric': key,
                       'paired_count': len(differences),
                       'mean_difference': float(np.mean([r[key] for r in differences])),
                       'ci_low': low, 'ci_high': high})
    return output


def validate_study(root, split, methods, pair_ids, budget):
    raw = read(root / split / 'summary.json')['runs']
    cache = read(root / 'report/measurements.json')
    expected = {(pair, method, seed) for pair in pair_ids for method in methods for seed in [0, 1, 2]}
    assert {(r['pair_id'], r['method'], r['seed']) for r in raw} == expected
    assert len(raw) == len(expected) == len(cache['runs'])
    lookup = {r['run_id']: r for r in cache['runs']}
    assert len(lookup) == len(raw)
    for row in raw:
        metadata_path = project_path(row['result_metadata'])
        metadata = read(metadata_path)
        measured = lookup[row['run_id']]
        assert file_sha256(metadata_path) == measured['result_metadata_sha256']
        assert file_sha256(project_path(row['selected_tensor'])) == metadata['selected_sha256'] == measured['selected_sha256']
        assert metadata['search_config']['budget'] == row['candidate_count'] == budget
        assert measured['final_feasible']
        for key in METRICS:
            assert math.isfinite(measured[key])
    baseline_ids = [r['pair_id'] for r in cache['baselines']]
    assert len(baseline_ids) == len(set(baseline_ids)) == len(pair_ids)
    assert set(baseline_ids) == set(pair_ids)
    return raw, cache


def main():
    manifest = read(PROJECT / 'resources/images/manifest.json')
    formal_pairs = {r['pair_id'] for r in manifest['evaluation_pairs']}
    pilot_pairs = {r['pair_id'] for r in manifest['pilot_pairs']}
    provenance = {}
    for root in ROOTS:
        assert read(root / 'status.json')['status'] == 'complete'
        for relative in ('protocol.json', 'report/measurements.json', 'evaluation/summary.json'):
            path = root / relative
            provenance[str(path.relative_to(PROJECT))] = file_sha256(path)
    verify_reference(ROOTS[0])
    verify_snapshot(ROOTS[2], read(ROOTS[2] / 'protocol.json'))
    studies = [validate_study(root, 'evaluation', methods, formal_pairs, 80)
               for root, methods in zip(ROOTS, [
                   ['risk', 'cma_landscape', 'cma_compensated'], ['cma_legacy'], ['cma_global_landscape'],
               ])]
    raw = [r for rows, _ in studies for r in rows]
    measurements = [r for _, cache in studies for r in cache['runs']]
    baselines = studies[0][1]['baselines']
    before = {(r['pair_id'], r['seed']): r for r in studies[0][0] if r['method'] == 'cma_landscape'}
    for rows, cache in studies[1:]:
        # Arrays and inputs are shared across seeds; validate them once per pair.
        for row in rows:
            if row['seed'] == 0:
                verify_pair(before[row['pair_id'], 0], row)
        originals = {r['pair_id']: r for r in baselines}
        for baseline in cache['baselines']:
            other = originals[baseline['pair_id']]
            assert baseline['selected_sha256'] == other['selected_sha256']
            for key in ('A', 'U', 'MUSIQ', 'F1', 'Q', 'T'):
                assert math.isclose(baseline[key], other[key], rel_tol=0, abs_tol=1e-10)
    assert Counter(r['method'] for r in raw) == Counter(dict.fromkeys(METHODS, 216))
    print('Verified all 1080 formal search outputs and shared pair artifacts.', flush=True)
    all_rows = measurements + baselines
    pairs = pair_means(all_rows)
    overall = aggregate(pairs)
    lookup = {r['method']: r for r in overall}
    overall = [lookup[m] for m in ORDER]
    scenes = aggregate(pairs, ('scene', 'method'))
    styles = aggregate(pairs, ('style_id', 'method'))
    paired = paired_differences(pairs, 3)
    key_contrasts = [r for t, ref in (
        ('cma_landscape', 'cma_global_landscape'),
        ('cma_landscape', 'cma_legacy'),
        ('cma_compensated', 'cma_landscape'),
    ) for r in paired_contrast(measurements, t, ref)]
    reliability = []
    for method in METHODS:
        entries = [r for r in measurements if r['method'] == method]
        reliability.append({
            'method': method, 'run_count': len(entries),
            'fallback_count': sum(r['fallback'] for r in entries),
            'feasible_count': sum(r['final_feasible'] for r in entries),
            **{key: sum(r[key] * direction > 0.01 for r in entries) / len(entries)
               for key, direction in [('delta_A', 1), ('delta_U', -1), ('delta_MUSIQ', 1)]},
        })
    budgets = []
    budget_raw = []
    budget_measurements = []
    for budget in (40, 80, 160):
        root = ROOTS[0] / f'budget{budget}'
        assert read(root / 'report/progress.json')['complete']
        rows, cache = validate_study(root, 'pilot', ['cma_compensated'], pilot_pairs, budget)
        entry = aggregate(pair_means(cache['runs']))[0]
        # One content image per scene makes the stratified content bootstrap
        # degenerate on pilot. Report means, not the zero-width pilot intervals.
        entry = {k: v for k, v in entry.items() if not k.endswith(('_ci_low', '_ci_high'))}
        budgets.append({'budget': budget, **entry})
        budget_raw += [{'budget': budget, **r} for r in rows]
        budget_measurements += [{'budget': budget, **r} for r in cache['runs']]
        for relative in ('report/measurements.json', 'pilot/summary.json'):
            path = root / relative
            provenance[str(path.relative_to(PROJECT))] = file_sha256(path)
    print('Verified all 108 budget-study outputs.', flush=True)
    report = OUT / 'report'
    report.mkdir(parents=True, exist_ok=True)
    charts(report, pairs, measurements, raw, 80)
    selections = comparison_images(report, raw, measurements)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, label in zip(axes, ('delta_A_mean', 'delta_U_mean', 'elapsed_s_mean'),
                              ('NIMA change', 'Nonuniformity change', 'Search time (s)')):
        ax.plot([r['budget'] for r in budgets], [r[key] for r in budgets], marker='o')
        ax.set(xlabel='Candidate budget', ylabel=label, xticks=[40, 80, 160])
        ax.grid(alpha=0.2)
    fig.suptitle('Exploratory pilot budget study: separate timed searches')
    save_figure(fig, report / 'figures', 'budget_comparison')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    comparisons = [('cma_landscape', 'cma_global_landscape'),
                   ('cma_landscape', 'cma_legacy'), ('cma_compensated', 'cma_landscape')]
    for ax, metric, title in zip(axes, ('delta_A', 'delta_U', 'delta_MUSIQ'),
                                 ('NIMA difference', 'Nonuniformity difference', 'MUSIQ difference')):
        selected = [next(r for r in key_contrasts if r['target']==t and r['reference']==ref
                         and r['metric']==metric) for t, ref in comparisons]
        values = np.array([r['mean_difference'] for r in selected])
        errors = np.array([[r['mean_difference']-r['ci_low'] for r in selected],
                           [r['ci_high']-r['mean_difference'] for r in selected]])
        ax.errorbar(values, range(3), xerr=errors, fmt='o', capsize=4, color='#397baa')
        ax.set_yticks(range(3), ['Regional - Global', 'Landscape - Legacy', 'Compensated - Landscape'])
        ax.axvline(0, color='gray', ls='--', lw=0.8)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.2)
    fig.suptitle('Paired contrasts with 95% content-cluster bootstrap intervals')
    save_figure(fig, report / 'figures', 'paired_contrasts')
    write_json(OUT / 'data.json', {
        'created_at': utc_now(), 'formal_searches': 1080, 'budget_searches': 108,
        'formal_baselines': 72, 'formal_pairs': 72, 'seeds': [0, 1, 2],
        'overall': overall, 'scenes': scenes, 'styles': styles, 'paired_ablations': paired,
        'key_contrasts': key_contrasts, 'reliability': reliability, 'budgets': budgets,
        'pair_metrics': pairs, 'measurements': measurements, 'baselines': baselines,
        'budget_measurements': budget_measurements,
    })
    write_json(OUT / 'run_index.json', {'formal': raw, 'budget': budget_raw})
    write_json(OUT / 'validation.json', {
        'status': 'complete', 'checked_at': utc_now(), 'formal_outputs_verified': len(raw),
        'budget_outputs_verified': len(budget_raw), 'checks': [
            'Exact expected pair/method/seed sets; no duplicates or missing runs',
            'Selected tensor and metadata SHA256 match the independent evaluation cache',
            'Shared baseline tensors, partitions, inputs and generation settings agree',
            'All formal runs use 80 candidates; all saved final outputs are style-feasible',
            'Original frozen GPU shared code/weights and global frozen snapshot verified',
        ], 'source_sha256': provenance,
    })
    blocks = []
    def add(text):
        blocks.append(text)

    add('# StyleRoute 全部正式实验结果汇总')
    add('截至 2026 年 12 月 5 日，正式主实验、旧评分补充、全局 α 补充和预算实验均已完成。'
        '区域参数化在相同新评分和候选预算下优于全局统一 α 的美学与不均匀度指标，但结构和轮廓保持有所下降；'
        '局部补偿进一步降低不均匀度，同时牺牲部分 NIMA 分数并增加耗时。当前结果支持有限预算下的指标收益与取舍。')
    add('## 实验范围和统计口径')
    add(table(['实验', '图对', '种子', '搜索方法或预算', '搜索次数'], [
        ['正式主实验', 72, '0/1/2', 'Risk、CMA-Landscape、CMA-Compensated', 648],
        ['旧评分补充', 72, '0/1/2', 'CMA-Legacy', 216],
        ['全局强度补充', 72, '0/1/2', 'CMA-Global-Landscape', 216],
        ['预算实验（pilot）', 12, '0/1/2', 'CMA-Compensated，40/80/160 候选', 108],
        ['合计', '正式 72；pilot 12', '—', '—', 1188],
    ]))
    add('正式集由 18 张内容图（海岸、山地、城市各 6 张）与 4 张风格图组合为 72 个图对；'
        'pilot 为独立的 3 张内容图与同一组风格图，共 12 个图对。AdaIN α=0.6 为共享基准，每个正式图对只计一次，'
        '不重复计算为三个种子。搜索次数不包含单独列示的基准。内容图为 512×512，风格图长边为 512，FP32；'
        '搜索设备为 RTX 5070 Laptop GPU，最终统一复评在 CPU 上执行。')
    add('统计先对同一图对的三个种子取均值，再对图对求均值。正式集 95% 区间使用按场景分层、按内容图整簇重采样的 '
        '2,000 次 bootstrap，保留同一内容对应的四种风格。区间未经多重比较校正。运行耗时包含单次搜索调用，'
        '不包含整个流水线初始化、磁盘导出和独立复评。')
    add('## 方法和评价指标')
    add(table(['方法', '区域强度控制', '自动搜索', '搜索评分', '补偿'], [
        ['AdaIN', '全图固定 α=0.6', '否', '—', '无'],
        ['Risk', '区域离散 α', '风险引导', '旧评分 Q+S', '无'],
        ['CMA-Legacy', '区域连续 α', 'CMA-ES', '旧评分 Q+S', '无'],
        ['CMA-Global-Landscape', '全图共享一个连续 α', '一维 CMA-ES', '新评分 A/U/Q', '无'],
        ['CMA-Landscape', '各区域独立连续 α', 'CMA-ES', '新评分 A/U/Q', '无'],
        ['CMA-Compensated', '各区域独立连续 α', 'CMA-ES', '新评分 A/U/Q', '局部校正，共享 β'],
    ]))
    add('A 为 NIMA-AVA 预测美学分数，越高越好；U 为固定内容支持域上的新增多尺度 Lab 不均匀度，越低越好；'
        'Q 为 VGG 结构误差，越低越好；T 为风格误差，作为约束 T≤1.05T₀；MUSIQ-AVA 只用于最终复评，越高越好；'
        'F1 为轮廓保持分数，越高越好。Δ 表示相对同一图对 AdaIN 的变化；Q/Q₀、T/T₀ 为逐次归一化后再聚合的比值，'
        '不能由总体 Q、T 均值直接相除替代。S 为区域 α 协调代价，不是通用感知质量指标。不同评分定义的 J 不直接比较。')
    add('## 六种方法的总体结果')
    add(table(['方法', 'NIMA A ↑', 'U ↓', 'MUSIQ ↑', '轮廓 F1 ↑'], [
        [NAMES[r['method']], f"{r['A_mean']:.4f}", f"{r['U_mean']:.4f}",
         f"{r['MUSIQ_mean']:.4f}", f"{r['F1_mean']:.4f}"] for r in overall]))
    add(table(['方法', 'ΔNIMA ↑', 'ΔU ↓', 'Q/Q₀ ↓', 'T/T₀（约束）', 'ΔMUSIQ ↑', 'ΔF1 ↑'], [
        [NAMES[r['method']], signed(r['delta_A_mean']), signed(r['delta_U_mean']),
         f"{r['Q_ratio_mean']:.4f}", f"{r['T_ratio_mean']:.4f}", signed(r['delta_MUSIQ_mean']),
         signed(r['delta_F1_mean'])] for r in overall]))
    add('CMA-Landscape 的平均 NIMA 最高；CMA-Compensated 的平均 U 最低。按总体 U 均值计算，相对 AdaIN，'
        f"两者分别降低 {-lookup['cma_landscape']['delta_U_mean']/lookup['adain']['U_mean']:.1%} 和 "
        f"{-lookup['cma_compensated']['delta_U_mean']/lookup['adain']['U_mean']:.1%}。"
        '该比例是总体均值的变化比例，不是逐图相对改善率的平均值。两种区域新方法相对 AdaIN 的 ΔMUSIQ 区间均跨零，'
        '不能据此声称独立美学模型确认了对基准的稳定提升。')
    add('### 相对 AdaIN 的均值变化和区间')
    add(table(['方法', 'ΔNIMA [95% 区间]', 'ΔU [95% 区间]', 'ΔMUSIQ [95% 区间]'], [
        [NAMES[m]] + [interval(next(r for r in paired if r['target']==m
                                   and r['reference']=='adain' and r['metric']==metric))
                     for metric in ('delta_A', 'delta_U', 'delta_MUSIQ')]
        for m in METHODS]))
    add('## 三组关键配对对照')
    metric_names = {'delta_A': 'ΔNIMA ↑', 'delta_U': 'ΔU ↓', 'Q_ratio': 'Q/Q₀ ↓',
                    'T_ratio': 'T/T₀', 'delta_MUSIQ': 'ΔMUSIQ ↑', 'delta_F1': 'ΔF1 ↑',
                    'elapsed_s': '搜索耗时差（秒）'}
    for target, reference, interpretation in [
        ('cma_landscape', 'cma_global_landscape',
         '在相同评分、评分掩码、风格约束、α 初始化、回退阈值和 80 次候选预算下，区域控制的 NIMA、U 和 '
         'MUSIQ 配对差异区间均不跨零，支持有限预算下区域自由度的额外收益。Q 和 F1 同时变差，说明结构保持存在代价。'
         '全局组通过全局 AdaIN 生成图像，只搜索一个 α；评分继续使用相同固定掩码。CMA 种群大小随维度变化，'
         '一维实现另修复了库的标准差向量 setter 兼容问题，保留原标准差上限。该对照不能证明区域控制在所有场景都必要，'
         '也不能证明一维全局最优已被找到。'),
        ('cma_landscape', 'cma_legacy',
         '新评分配置提高 NIMA 并降低 U，同时 Q 比值和轮廓 F1 变差；MUSIQ 的配对差异区间跨零。'
         '该对照包含目标项变化及回退阈值变化（1e-9 到 0.002），反映评分配置整体变化，不能归因到某个单独评分项。'),
        ('cma_compensated', 'cma_landscape',
         '补偿进一步降低 U 和 Q/Q₀，但 NIMA 略降；MUSIQ、T/T₀ 和 F1 的差异区间跨零。'
         '平均搜索耗时由 37.13 秒增至 43.18 秒，约增加 16.3%。该对照同时加入补偿、β 联合搜索维度和补偿预搜索候选，'
         '不能只归因于校正算子本身。'),
    ]:
        add(f"### {NAMES[target]} 减 {NAMES[reference]}")
        selected = [r for r in key_contrasts if r['target'] == target and r['reference'] == reference]
        add(table(['指标', '配对平均差 [95% 区间]', '配对图数'], [
            [metric_names[r['metric']], interval(r), r['paired_count']]
            for r in selected if r['metric'] in metric_names]))
        add(interpretation)
    add('## 可靠性与运行代价')
    add(table(['方法', '搜索次数', '候选/次', '平均秒/次', '回退次数与比例', '最终风格可行率', '候选可行比例'], [
        [NAMES[m], 216, 80, f"{lookup[m]['elapsed_s_mean']:.2f}",
         f"{next(r['fallback_count'] for r in reliability if r['method']==m)}/216 ({lookup[m]['fallback_mean']:.1%})",
         '100%', f"{lookup[m]['candidate_feasible_fraction_mean']:.1%}"] for m in METHODS]))
    add(table(['方法', 'NIMA 改善运行比例', 'U 改善运行比例', 'MUSIQ 改善运行比例'], [
        [NAMES[r['method']], f"{r['delta_A']:.1%}", f"{r['delta_U']:.1%}", f"{r['delta_MUSIQ']:.1%}"]
        for r in reliability]))
    add('改善比例按 216 次运行统计，阈值为 0.01 分数单位；这是报告约定，不是人眼可察觉阈值。'
        '回退表示未达到各方法自己的目标改进阈值，回退图像仍纳入汇总。全局搜索相比区域 CMA-Landscape 更快，'
        '但新区域方法的收益更大。最终风格可行率为 100% 不表示搜索过程每个候选都可行，也不表示人类偏好获胜率为 100%。')
    add(table(['方法', '区域协调代价 S 均值', '补偿强度 β 均值'], [
        [NAMES[r['method']], f"{r['S_mean']:.4f}", f"{r['beta_mean']:.4f}"] for r in overall]))
    add('全局共享 α 时 S 恒为 0；旧评分显式惩罚 S，新评分将其作为诊断项记录。'
        '因此不能用 S 的高低跨参数化宣称视觉接缝更少。补偿 β 为全图共享标量，作用于固定内容分区内的局部校正。')
    add('## 预算实验')
    add(table(['候选预算', '图对×种子', 'ΔNIMA ↑', 'ΔU ↓', 'ΔMUSIQ ↑', 'Q/Q₀ ↓', 'ΔF1 ↑', '秒/次'], [
        [r['budget'], '12×3', signed(r['delta_A_mean']), signed(r['delta_U_mean']),
         signed(r['delta_MUSIQ_mean']), f"{r['Q_ratio_mean']:.4f}", signed(r['delta_F1_mean']),
         f"{r['elapsed_s_mean']:.2f}"] for r in budgets]))
    add('40→80→160 候选的均值趋势为 NIMA 提高、U 降低、耗时增加；MUSIQ 均值也提高，轮廓 F1 相对基准的下降扩大。'
        '80 为主实验的固定预算，160 展示额外预算的探索性收益。此处只有每类 1 张 pilot 内容图，共 3 个内容簇，'
        '按场景分层后每层只剩一个簇，原始 bootstrap 区间退化为均值点，故此处仅报告均值，不使用这些零宽区间作推断。'
        'pilot 和 evaluation 内容不同，预算表不与正式表直接混合，也不据此声称 80 是统计意义上的最优预算。')
    add('## 按场景和风格分组')
    add('山地中两种区域新方法的 ΔMUSIQ 均值约 +0.09；城市中约 −0.02，说明代理美学收益随场景变化。'
        '以下分组表只描述均值，分组后区间与样本量见完整统计数据。')
    add(table(['风格 ID', '风格参考'], [[r['id'], r['label_zh']] for r in manifest['style_images']]))
    for group_name, entries, key in [('场景', scenes, 'scene'), ('风格参考', styles, 'style_id')]:
        add(f'### {group_name}')
        add(table([group_name, '方法', '图对数', 'ΔNIMA ↑', 'ΔU ↓', 'ΔMUSIQ ↑'], [
            [SCENES.get(r[key], r[key]), NAMES[r['method']], r['pair_count'],
             signed(r['delta_A_mean']), signed(r['delta_U_mean']), signed(r['delta_MUSIQ_mean'])]
            for r in sorted(entries, key=lambda r: (r[key], ORDER.index(r['method'])))
            if r['method'] != 'adain']))
    add('每个场景包含 24 个正式图对；每种风格包含 18 个正式图对。分组结果用于描述异质性，'
        '不能把共享内容、共享风格的图对当作相互独立样本扩大证据。完整分组指标和区间保存在 data.json。')
    add('## 论文可采用的结论')
    add('在 72 个固定风景图对、三个随机种子及每次 80 个候选的条件下，采用相同新评分的区域自适应强度搜索，'
        '相较全局统一强度搜索获得更高的 NIMA 分数（配对差 +0.2031，95% 区间 [0.1621, 0.2455]）、'
        '更低的不均匀度（−0.4874，[−0.6850, −0.3108]），以及更高的独立 MUSIQ 分数（+0.0615，[0.0199, 0.1051]）。'
        '区域搜索同时增加结构误差并降低轮廓保持，表明其收益伴随结构保真的取舍。加入局部补偿与联合搜索后，'
        '不均匀度进一步下降，但 NIMA 略降且耗时增加。结果支持该数据集和固定预算下区域控制的贡献，'
        '尚不足以证明普遍的人类感知优势或区域控制的普遍必要性。')
    add('## 适用边界')
    add('数据来自人工挑选的 Wikimedia Commons 风景照片与 Met 风格图，不是 Places365；正式内容仅 18 张，'
        '不能用 216 个种子运行替代内容样本数量。pilot 与正式集共享风格，未测试未见风格泛化。'
        'NIMA 和 MUSIQ 都使用 AVA 数据训练，交叉检查仍属于自动代理评价；尚无人类盲评证据。'
        'SLIC 分区不等于语义分割，降低 U 也可能抑制希望保留的艺术纹理。有限预算 CMA-ES 不保证全局最优。'
        'Risk 改变了搜索空间和目标函数，不能单独解释为搜索算法消融。')
    add('## 图表与真实图像对照')
    for name, caption in [
        ('quality_distributions', '六种方法的图对级质量分布'),
        ('reliability_and_cost', '搜索代价与可行性'),
        ('paired_contrasts', '三组关键配对差异及 95% 区间'),
        ('search_curves', '分开绘制新旧评分的可行档案改进曲线'),
        ('quality_tradeoffs', '美学、不均匀度与补偿诊断'),
        ('scene_comparison', '场景分组'),
        ('style_id_comparison', '风格分组'),
        ('budget_comparison', 'pilot 预算对照'),
    ]:
        path = report / 'figures' / f'{name}.png'
        if path.exists():
            add(f'![{caption}](report/figures/{name}.png)')
    add('真实图像对照使用种子 0；按完整方法的 U 降幅选择各场景最大、中位和最小案例。'
        '所有方法使用相同的局部裁剪坐标，裁剪由相对 AdaIN 的最大像素变化位置确定。'
        '选例和像素变化只服务于定位，不等于整体感知质量排名。')
    for entry in selections:
        add(f"![{entry['scene']} {entry['role']}](report/{entry['file']})")
    add('## 原始结果与校验记录')
    for root in ROOTS:
        relative = Path('..') / root.name
        report_path = 'combined/report/index.html' if root == ROOTS[2] else 'report/index.html'
        add(f'- [{root.name} 原始报告]({relative.as_posix()}/{report_path})')
    add('- [全部指标与统计数据](data.json)\n- [逐次运行及原始文件索引](run_index.json)\n'
        '- [完整性与源文件校验记录](validation.json)')
    add('仅纳入已完成的正式实验与正式预算补充。被 GPU 实验替代的 CPU 未完成批次、早期 pilot、GPU 探测、'
        '失败批次、测试产物和发布副本不重复计入。原始目录不改写、不移动。')
    document = '\n\n'.join(blocks) + '\n'
    (OUT / '汇总.md').write_text(document, encoding='utf-8')
    import re
    body = []
    for block in blocks:
        lines = block.splitlines()
        if block.startswith('#'):
            count = len(block) - len(block.lstrip('#'))
            body.append(f'<h{count}>{html.escape(block[count:].strip())}</h{count}>')
        elif block.startswith('| '):
            rows = [[v.strip().replace('\\|', '|') for v in line.strip('|').split('|')]
                    for i, line in enumerate(lines) if i != 1]
            body.append('<div class="table"><table>' + ''.join(
                '<tr>' + ''.join(f'<{"th" if i == 0 else "td"}>{html.escape(v)}</{"th" if i == 0 else "td"}>'
                                for v in row) + '</tr>' for i, row in enumerate(rows)) + '</table></div>')
        else:
            escaped = html.escape(block)
            escaped = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', r'<figure><img alt="\1" src="\2"><figcaption>\1</figcaption></figure>', escaped)
            escaped = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', escaped)
            body.append('<p>' + escaped.replace('\n', '<br>') + '</p>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>StyleRoute 全部正式实验结果汇总</title>
<style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#24313a;max-width:1350px;margin:32px auto;padding:0 24px}h1{font-size:30px}h2{margin-top:40px}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px}th,td{padding:8px 12px;border:1px solid #d7dce0;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eaf0f4}.table{overflow-x:auto;margin:20px 0}img{max-width:100%;height:auto}figure{margin:25px 0}figcaption{color:#56616a}a{color:#1b668b}</style>
''' + '\n'.join(body) + '</html>'
    (OUT / 'index.html').write_text(page, encoding='utf-8')
    print(f'Complete: {OUT}; 1080 formal searches + 108 budget searches.', flush=True)


if __name__ == '__main__':
    main()
