# 活动日程实验 / Event calendar experiment

> 本文件在运行之前写好（2026-12-04），下面的设定、比较和判断标准都是事先固定的，看了结果之后不再修改。
> Written before running (2026-12-04). Settings, comparisons and decision rules are fixed in advance.

## 目的 / Purpose

检验海浜幕張周边场馆的**原定活动日程**能否改善 24 小时后的人流预测，尤其是高峰日；以及有了日程之后，推文（提到预测日的条数）还有没有额外信息。

Does the originally scheduled event calendar of the venues around Kaihin-Makuhari improve 24 h-ahead crowd forecasts, especially on peak days, and do tweets naming the day add anything once the calendar is known?

## 数据 / Data（只读 / read-only）

| 内容 | 位置 |
|---|---|
| 罗德一军主场比赛 | `Event Calendar/zozo_marine_games_2026.csv`（NPB 官方） |
| 幕张メッセ活动 | `Event Calendar/makuhari_messe_events_2026.csv`（官网日历） |
| 其他活动（高中棒球、花火大会、SUMMER SONIC、ONE OK ROCK、11 月两场） | `Event Calendar/supplementary_events_2026.csv`（各官方来源） |
| 推文条数 [7天] | `Target-Day Tweet Experiment/Data/target_day_features.csv` |
| 人流、折、特征、LightGBM、评分 | `Baseline Model/`（只 import，不修改，不写 `__pycache__`） |

来源、访问日期和网页快照见 `Event Calendar/README.md`。

## 关于“事前已知”的假设 / Ex-ante assumption

- **假设所有日程（日期和开始时间）在预测时刻 O = T − 24 h 之前都已公布，没有逐一核实。**
- 中止的活动一律按原定计划视为举行（中止通常当天或前一天才公布）。
- 比分、入场人数、天气决定等事后信息一律不用。
- 因此结论是“**原定日程**的预测价值”。

## 特征 / Features（按目标小时 T 所在的日期 D；只给幕张，新横浜为空值）

**ZOZO 球场和海浜公园**

| 特征 | 定义 |
|---|---|
| `stadium_type` | 0 无；1 罗德一军比赛（含后来中止的）；2 其他棒球（高中棒球含开幕式、粉丝节、OB 赛）；3 大型演出（演唱会、音乐节、花火大会）。同一天有多个时取 3 > 1 > 2 |
| `stadium_rel_hour` | T 的小时减去当天 ZOZO/公园活动的开始时刻（取最早的；“开演、开赛、开始”时刻，不用开场时刻）。没有活动或开始时间不明为空值 |

**幕张メッセ**（排除持续 60 天以上的常设展示，即 `幕張謎解迷宮`）

| 特征 | 定义 |
|---|---|
| `messe_public` | 当天有没有大众活动（“对象/入场料”里含“一般”） |
| `messe_trade` | 当天有没有业界活动（不含“一般”） |
| `messe_halls_public` | 大众活动占用的展示厅数（1–11 号厅，按厅号去重）。没有占厅为 0。展览馆官网没写厅号时，查展览馆页面链接的主办方官网（`Event Calendar/messe_halls_supplement_2026.csv`）；仍查不到则为空值 |
| `messe_halls_trade` | 业界活动占用的展示厅数，规则同上 |
| `messe_music` | 当天有没有音乐类活动（类别“音楽イベント”） |

- 厅号的补充规则是 2026-12-04 看覆盖表时、运行实验之前定下的：当时只有两个活动厅号不明（东京游戏展、UNISON SQUARE GARDEN 7/15），按规则前者补为 1–11 号厅，后者主办方也没写，仍为空值。
- `stadium_type` 以整数 0–3 输入（冻结的 `lgbm.fit` 只把站点和日类型当类别变量），树可以分多次切分。
- 不用“活动个数”：官网把一个大型展会拆成 16–25 条（例如 SMART ENERGY WEEK），个数会严重夸大规模。
- SUMMER SONIC 同时出现在 ZOZO（`stadium_type` = 3）和幕张メッセ（音乐活动、占厅数），分别描述两个场馆的使用，不算重复。
- 故意不加的特征：大活动前一天等。这类想法来自看过的高峰日（如 8/13），加进去会高估效果。

**“有无”对照用的两个标记**：`stadium_any`（`stadium_type` > 0）、`messe_any`（当天有任何活动）。

## 模式 / Modes

| 模式 | 加在冻结基准上的特征 |
|---|---|
| baseline | 无（冻结的 LightGBM 残差版） |
| presence | `stadium_any`, `messe_any` |
| **calendar（主要）** | 上面 7 个日程特征 |
| count7d | 推文条数 [7天]（推文实验的 `tw7d_n`，在本实验中重跑） |
| calendar+count7d | 7 个日程特征 + `tw7d_n` |

## 训练 / Training

- 冻结的 LightGBM 残差版，新横浜和幕张一起训练，与冻结时相同。
- **各自调参（主要）**：同一套 12 组候选、同样的验证块和规则，每种模式各自选参数和树数。测试集不参与任何选择。
- **固定配置（对照）**：每折沿用冻结时选定的参数和树数（8 月 7/60/5.0/33 棵，9 月 7/60/0.0/532 棵，10 月 7/60/5.0/89 棵），只是加不加特征。
- 先检查 baseline（各自调参）能否完全重现冻结的预测（相差 < 1e-6），不能就停止。

## 比较与判断标准 / Comparisons and decision rule

**主要假设**（唯一的主要比较）：calendar vs baseline，幕张高峰日（29 天，`is_peak_hourly`）。

**次要比较**：

| 比较 | 回答的问题 |
|---|---|
| calendar vs presence | 类型和规模是否比只说“有没有活动”更有用 |
| calendar vs count7d | 这套日程特征与这套推文特征，哪个表现更好 |
| calendar+count7d vs calendar | 已知日程之后，提到预测日的推文条数还有没有增量 |

**统计方法**：

- **主要**：按天的 MAE 配对差值（A − B），用**按自然周（周一至周日）分块的 bootstrap** 求 95% 区间（10,000 次，随机种子 20261204）。连续几天来自同一场活动时误差相关，所以按周整块抽样。同时报告相对差值（%）。
- **参考**（不作硬性要求）：配对 t 检验和 Wilcoxon，以及 4 个比较内的 Holm 校正。
- **判断“日程有用”**需要同时满足：
  1. 各自调参下，calendar vs baseline 在幕张高峰日的 95% 区间完全在 0 以下；
  2. 固定配置下方向相同（calendar 的高峰日 MAE 也低于 baseline）。
- 次要比较按同样方法报告区间，但没有做多重校正，只作参考。
- 全部日子（92 天）和非高峰日（63 天）用同样方法报告，用于确认平常日没有变差。新横浜全部日子单独报告，用于确认合训后没有被连带影响。

## 描述性结果 / Descriptive results（不做检验）

- 按活动类型（罗德比赛日、其他棒球日、大型演出日、只有展览馆大众活动、只有展览馆业界活动、无活动）分别列出各模式的 MAE。
- 高峰日：日峰值低估比例、峰值时刻相差几小时，按活动类型分组。
- 8/13（无日程活动的高峰日）作为误差案例单独列出。

## 事先说明的局限 / Known limitations

- “大型演出”整个期间只有 3 场独立活动（花火大会、SUMMER SONIC、ONE OK ROCK），共 6 天，全部在测试月份；8 月折的训练期（7 月）一场都没有。相关结论只能当作个案。
- 占 8 个展示厅的业界大展从 9 月才出现（9/9–11 起）；9 月折的训练期（7–8 月）里业界活动最多占 3 个厅，只有 10 月折见过这种规模。
- ONE OK ROCK、高中棒球半决赛和决赛没有开始时间。
- 幕张イベントホール可能没列全；海浜公园的其他活动无法核实；小型 ZOZO 活动可能有遗漏。
- 展览馆“对象”里只要含“一般”就算大众活动，部分以业界为主、也接受一般观众的展会会被算作大众活动。
- 只有一个随机种子（与冻结时相同）。

## 之后的两个阶段（现在就固定）/ Later phases (fixed now)

1. **LSTM L3（中期发表后，无论 LightGBM 结果如何都做）**：L3 vs L3 + calendar 的 7 个特征，同样的折、同样的输入可用规则、10 个种子（42–51）。按天的周分块区间为主，并报告按种子的结果。
2. **11 月最终检验（8–10 月结果定稿、特征不再改动之后，只跑一次）**：
   - 只比较 LightGBM（各自调参）的 calendar vs baseline；
   - 评分 2026-11-01 00:00 至 11-29 23:00（11/30 只有到 10:00 的数据，不用）；
   - 训练标签截止 2026-10-31 00:00；验证块 10/17 00:00 至 10/31 00:00（14 天，规则同 9、10 月折）；
   - 高峰日用同样的规则（训练期同站、同日类型、同小时的中位数）；
   - 11 月没有罗德比赛，ZOZO 只有 2 场其他活动，所以主要检验展览馆特征；高峰日约 5 天，报告逐日差值、方向和区间，作为补充证据；
   - 之前筛选车站时数过 11 月的高峰日，但从未在 11 月评估过任何模型。

## 文件 / Files

| 文件 | 内容 |
|---|---|
| `build_calendar_features.py` | 由日程文件生成逐小时特征和覆盖表 → `Data/` |
| `run_calendar_experiment.py` | 检查 baseline 重现，跑各模式（各自调参和固定配置），评分、区间、检验 → `Results/` |
| `run_november_check.py` | 11 月最终检验（2026-12-04 只运行一次）：先用 10 月折做安全检查，再比较 calendar vs baseline → `Results/november/` |

## 运行 / Running（在仓库根目录 / from the repo root）

```powershell
& "Baseline Model/venv/Scripts/python.exe" "Event Calendar Experiment/build_calendar_features.py"
& "Baseline Model/venv/Scripts/python.exe" "Event Calendar Experiment/run_calendar_experiment.py"
```
