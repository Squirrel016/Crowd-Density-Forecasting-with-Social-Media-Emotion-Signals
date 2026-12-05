# 提到预测日的推文实验 / Target-day tweet experiment

> 本文件在运行之前写好（2026-12-04），下面的设定和比较都是事先固定的，看了结果之后不再修改。
> Written before running (2026-12-04). The settings and comparisons below are fixed in advance and not changed after seeing results.

## 目的 / Purpose

以前按**发布时间**汇总车站关键词推文的情绪（Event Model v4），修正日期后没有增益。这次改为按**推文提到的日期**对齐（思路参考 Tsukada et al. 2020）：预测 D 日 h 点时，只用提到 D 日、并且在预测起点之前发出的推文。

回答两个问题：
1. 提到预测日的推文**条数**有没有用？
2. 在条数之上，这些推文的**情绪**有没有额外帮助？（主要问题）

Earlier, emotion aggregated by posting time gave no gain after the date fix. Here tweets are aligned by the date they mention. Questions: (1) does the number of tweets naming the target day help; (2) does their emotion help beyond that count (main question).

## 数据 / Data（只读 / read-only）

| 内容 | 位置 | 说明 |
|---|---|---|
| 推文和情绪分数 | `Archive/2026 Old Tweets and Emotion Scores/Emotion Analyze Model/Data/scores_kaihinmakuhari_B.csv` | 方案 B（场馆名：幕張メッセ、ZOZOマリンスタジアム、ZOZOマリン），21,842 条，2026-06-30 09:11 至 10-31 23:20（JST）。原文与清洗后 JSON 的 `fullText` 一致。原位读取，不移动 |
| 人流、折、特征、LightGBM、评分 | `Baseline Model/` | 只 import，不修改（不写 `__pycache__`） |

**只用方案 B**（2026-12-04 决定）：“提到明天”的推文约九成来自 B；A（站名）和 C（地名+活动词）不用。以前放弃 B、C 时所依据的比较用的是日期错位的数据，所以那个理由已不成立。
Scheme B (venue names) only, decided 2026-12-04.

## 定义 / Definitions

- **提到 D 日**：
  - 词：明日（不含 明日香、明日葉）、あした、明天、明朝、明晩、あす（后接助词或标点）→ 发布日（JST）+ 1 天；
  - 日期：`M月D日` 或 `M/D`，按 2026 年、6–12 月解释，只取发布日之后 1–60 天的日期。
  - 一条推文可以提到多天，每一天各算一次。
- **清洗**：只留确实含关键词的推文（`exact_match`）；同一文本（去掉 URL 后的前 80 字）指向同一天的，只留最早发的一条。
- **时间**：目标小时 T = D 日 h 点，预测起点 O = T − 24 h（和人流特征相同）。只用发布时间在 **[O − W, O)** 内的推文：
  - **7 天窗口（主窗口）**：W = 7 天，即 D−8 日 h 点至 D−1 日 h 点；
  - **1 天窗口**：W = 1 天，即 D−2 日 h 点至 D−1 日 h 点。
- **特征**（只给幕张的行；新横浜的行是空值，表示“没有推文数据”）：
  - `n`：条数，没有推文时为 0；
  - `pos`：平均正面概率（`positive_prob`）；
  - 8 种情绪：`writer_*` 截到 [0, 3] 后除以 3，再取平均（与 v3/v4 相同）；
  - 没有推文时，情绪是空值（LightGBM 直接处理空值）。

## 模式 / Modes（每个窗口各跑一遍 / for each window）

| 模式 | 加在冻结基准上的特征 |
|---|---|
| baseline | 无（冻结的 LightGBM 残差版） |
| count | `n` |
| count+polarity | `n`, `pos` |
| count+emotion8 | `n` + 8 种情绪 |
| count+both | `n`, `pos` + 8 种情绪 |

## 训练与评价 / Protocol

- 模型：冻结的 LightGBM 残差版（`lgbm.predict_residual`）。新横浜和幕张一起训练，和冻结时完全相同，只是多了几列特征。
- 调参：同一套 12 组候选、同样的验证块和规则（`protocol.py`），每种模式各自选参数。测试集（8–10 月）不参与任何选择。
- **先检查 baseline 能否完全重现冻结结果**（与 `Baseline Model/Results/baselines/pred_LightGBM_residual.csv` 的预测值相差 < 1e-6）。不能重现就停止，不跑其他模式。
- 主要指标：**幕张高峰日 MAE**（29 天，`is_peak_hourly`）。同时报告幕张全部日子（92 天）、非高峰日（63 天），以及新横浜全部日子（新横浜没有推文特征，只用来确认没有被连带影响）。

## 事先固定的比较 / Pre-declared comparisons

共 8 个，按天配对（双侧 t 检验和 Wilcoxon）：

| 比较 | 个数 |
|---|---|
| count+polarity、count+emotion8、count+both 各自 vs count（每个窗口） | 6 |
| count vs baseline（每个窗口） | 2 |

- t 检验和 Wilcoxon 的 p 值各自在这 8 个比较里做 **Holm 校正**；两者校正后都 < 0.05 才算显著。
- 主要结论只看**幕张高峰日**。全部日子和非高峰日也做同样 8 个比较，只作参考。
- 7 天窗口是主窗口；两个窗口之间不直接比较。
- 只有出现显著改善，才考虑之后加到 LSTM L3 上验证（不在本实验内）。

## 已知局限 / Known limitations

- 推文噪声不额外过滤：截止日、发售、别处的“明日”、与人流无关的日期都会混入。
- 采集误差：同一查询隔几周重采，条数相差 0–35%，条数特征带有这部分误差。
- 推文从 2026-06-30 09:11 开始，7 月第一周的 7 天窗口不完整；只影响 8 月那一折的训练数据。
- LightGBM 用 `feature_fraction = 0.9`：加列会改变随机抽列，所以即使新列完全没用，结果也会有小差别。
- 和冻结时一样只有一个随机种子，按天检验不包含训练随机性。

## 文件 / Files

| 文件 | 内容 |
|---|---|
| `build_target_day_features.py` | 选出提到预测日的推文，按两个窗口算逐小时特征 → `Data/target_day_features.csv`（只有数字，不含推文原文） |
| `run_target_day_experiment.py` | 检查 baseline 重现，跑 9 个模式，评分、检验 → `Results/` |
| `Results/RESULTS.md` | 结果汇总 |
| `Results/pred_*.csv`, `Results/lgbm_tuning.csv`, `Results/day_tests.csv` | 各模式的测试预测、调参记录、按天检验 |

## 运行 / Running（在仓库根目录 / from the repo root）

```powershell
& "Baseline Model/venv/Scripts/python.exe" "Target-Day Tweet Experiment/build_target_day_features.py"
& "Baseline Model/venv/Scripts/python.exe" "Target-Day Tweet Experiment/run_target_day_experiment.py"
```
