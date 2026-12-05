# 全局 α 自动搜索对照实验

完成时间为 2026 年 12 月 5 日 18:09（Asia/Shanghai）。正式集 72 个图对 × 种子 0/1/2，新增 **216 次搜索**，每次 80 个候选；全部输出通过风格可行性检查并完成统一复评。

该方法通过全局 AdaIN 生成结果，只优化一个全图共享的连续 α，关闭补偿。评分继续使用与区域方法相同的固定内容掩码、新评分、约束、预搜索强度和回退阈值。CMA 种群大小随维度调整；一维搜索修复了 cma 4.6.0 标准差向量 setter 的兼容问题，保留原标准差上限。

- [六方法完整汇总](../results-summary-20261205/README.md)：纳入本次实验、原主实验、旧评分对照与预算实验。
- [四种搜索方法及共享基准的配对报告](combined/report/index.html)、[配对统计表](combined/report/paired_ablations.csv)、[总体结果](combined/report/overall_results.csv)。
- [全局组全部独立复评记录](report/measurements.json)、[216 次搜索索引](evaluation/summary.json)、[运行表](evaluation/runs.csv)。
- [完整搜索轨迹与元数据 ZIP](records/global_search_records.zip)：216 个 JSONL 轨迹及结果/输入/区域元数据；解压到本目录可恢复记录布局。
- [冻结源码和配置](provenance/snapshot)、[正式协议](protocol.json)、[补充协议](supplement_protocol.json)、[运行状态](status.json)。

区域 CMA-Landscape 减本全局组的配对差异为：NIMA +0.2031，U −0.4874，MUSIQ +0.0615；三项 95% 内容簇 bootstrap 区间均不跨零。区域组的结构和轮廓保持同时略差。该对照支持固定数据和预算下区域控制的贡献，不能证明一维全局最优已找到，也不能证明区域控制在所有场景都必要。

GitHub 不会将仓库内 HTML 自动发布成网站。可在线阅读 Markdown 和图表；下载结果目录后在本地打开 HTML。

## 复现与数据范围

仓库活动代码早于本补充实验；本次提交保留活动代码，提供运行本批次的完整冻结版本。复现应在独立项目拷贝中使用 `provenance/snapshot/` 内的源码及资源配置，按 `provenance/team.json` 和 `provenance/experiment.json` 运行。结果构建器位于 `src/experiments/global_supplement.py` 的冻结副本中。恢复冻结布局与环境、准备对应权重后，可运行 `python -m src.experiments.global_supplement --reference outputs/experiments/report-gpu-20261130 --out-root outputs/experiments/report-global-reproduction`。

此发布沿用既有结果发布范围：上传全部报告、统计、图表、代表性图像对照、搜索轨迹、元数据、冻结源码配置和权重指纹。逐次完整 PNG/FP32 图像、区域二进制数组和模型权重保留在本地，不在本次 Git 提交中；完整性记录是对原始本地结果的校验，不表示这些二进制文件已上传。

原始输入图已在 [仓库资源目录](../../../resources/images/README.md) 发布；[图像署名](IMAGE_ATTRIBUTIONS.csv)、[第三方许可](THIRD_PARTY.md)与 [许可证文本](LICENSES/)随结果附带。
