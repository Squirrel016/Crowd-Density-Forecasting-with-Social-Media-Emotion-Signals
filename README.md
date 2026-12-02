# 车站周边人流预测 / Crowd forecasting around Japanese stations

> **中文**：硕士研究。用逐小时人流预测海浜幕張站（主）和新横浜站（对照）周边 **24 小时后**的人流，检验外部信息（活动日程、天气、社交媒体情绪）能否超过历史规律。
>
> **English**: Master's research. Forecasts hourly crowd **24 hours ahead** around Kaihin-Makuhari (main) and Shin-Yokohama (contrast), and tests whether outside information (event calendar, weather, social-media emotion) adds anything beyond historical patterns.

## 现状 / Status (2026-12-02)

| 项目 / Item | 状态 / Status |
|---|---|
| 人流数据 / Crowd data | 14 站，2026-06-30 11:00 至 2026-11-30 10:00，日期已修正 / 14 stations, dates corrected |
| 基准 / Baseline | **已冻结**：LightGBM 残差为主，LSTM L6 / L3 / L0 和历史中位数为对照 / **frozen** |
| 情绪特征 / Emotion features | 修正日期后没有增益 / no gain after the date fix |
| 活动日程 / Event calendar | 已收集（可能不完整），**尚未加入模型** / collected (possibly incomplete), not yet in the model |
| 天气 / Weather | 未开始 / not started |

测试集 MAE（8–10 月，92 天；人） / Test MAE (Aug–Oct, 92 days, people):

| 模型 / Model | 幕张全部 / MK all | 幕张高峰 29 天 / MK peak | 幕张非高峰 / MK non-peak | 新横浜全部 / SY all |
|---|---|---|---|---|
| **LightGBM 残差 / residual** | **541** | 936 | **360** | **534** |
| LSTM L6 | 582 | 963 | 406 | 535 |
| LSTM L3（无额外特征 / no extra features） | 583 | **821** | 473 | 720 |
| LSTM L0 | 593 | 845 | 478 | 692 |
| 历史中位数 / historical median | 554 | 971 | 362 | 618 |

LightGBM 在幕张比历史中位数好 2.3%，不显著（p=0.27）。高峰日误差仍是非高峰日的约 2.6 倍。8–10 月测试集已看过多次，**不再据此调参**。
LightGBM beats the median by 2.3 % at Makuhari, not significant. Peak-day error is still about 2.6× the non-peak error. The test months have been viewed many times; **they are no longer used for tuning**.

## 文件夹 / Folders

| 文件夹 / Folder | 内容 | Contents |
|---|---|---|
| `Crowd Data/` | 原始人流文件 `raw/`、预处理脚本、处理后的总表 `crowd_hourly.csv`、站点对照表 | raw crowd files, preprocessing script, hourly table, station mapping |
| `Baseline Model/` | 冻结的基准：数据、折、评分、特征、LightGBM、LSTM，以及运行脚本和 `venv` | frozen baseline: data access, folds, scoring, features, LightGBM, LSTM, run script, `venv` |
| `Event Calendar/` | 幕张的活动日程（ZOZO 球场、幕张展览馆）及抓取脚本 | Makuhari event calendars and the collection script |
| `Social Media Data/` | 方案 A 推文的采集配置、清洗脚本、原始和清洗后数据 | scheme A tweets: collection configs, cleaning script, raw and cleaned data |
| `Emotion Analyze Model/` | 推文情绪打分、方案 A 特征、模型说明文档 | tweet emotion scoring, scheme A features, model notes |
| `Archive/` | 试点、旧实验、开发过程（各有 README） | pilot, old experiments, development history (each with a README) |

`Baseline Model/` 内部 / inside:

| 文件 / File | 用途 / Purpose |
|---|---|
| `common.py` | 数据读取、折、节假日 / data access, folds, holidays |
| `features.py`, `check_features.py` | 15 个防泄漏特征及检查 / leakage-safe features and their checks |
| `evaluate.py`, `naive.py` | 评分、按天配对比较、历史中位数 / scoring, day-level comparison, median |
| `protocol.py` | 固定的训练、验证、测试规则 / fixed training, validation and test rules |
| `lgbm.py`, `lstm.py` | 两类模型 / the two model families |
| `run_baselines.py` | 一条命令重跑冻结的基准 / reruns the frozen baselines |
| `scaling.py`, `time_encoding.py` | 供 `lstm.py` 使用 / used by `lstm.py` |
| `Results/baselines/` | 预测与汇总 / predictions and tables |

## 运行 / Running

大数据（人流表、推文、打分）按 `.gitignore` 不在 git 里。 / Large data is git-ignored.

```powershell
# 1. 由原始人流文件生成总表 / build the hourly table (needs Crowd Data/raw)
& "Baseline Model/venv/Scripts/python.exe" "Crowd Data/preprocess_crowd_data.py"
# 2. 特征检查 / feature and leakage checks
& "Baseline Model/venv/Scripts/python.exe" "Baseline Model/check_features.py"
# 3. 重跑基准，约 10 分钟 / rerun the baselines, about 10 minutes
& "Baseline Model/venv/Scripts/python.exe" "Baseline Model/run_baselines.py"
```

设置 `PYTHONIOENCODING=utf-8`，以便输出日文文件名。 / Set `PYTHONIOENCODING=utf-8` for Japanese output.

## 重要约定 / Important conventions

- 文件名 `M月D日10時−11時` 的内容是**下载前的 24 小时**（前一天 11:00 至当天 10:00）。 / Raw file names denote the download time; the file holds the 24 h before it.
- 预测提前 24 小时：预测 T 时刻时，只用 T−24 及以前的行；训练标签也只用当时已知的。 / Only rows up to T−24 are used; training labels must already be known.
- 假定数据源每整点准时更新，不计发布延迟。 / Assumes an ideal source that updates every hour on the hour.
- 高峰日标签只用于报告，不用于训练或选择。 / Peak-day labels are used for reporting only.

## 技术 / Tech

Python · PyTorch · LightGBM · scikit-learn · pandas / NumPy · Hugging Face Transformers（情绪打分：`llm-book/bert-base-japanese-v3-wrime-sentiment`、`patrickramos/bert-base-japanese-v2-wrime-fine-tune`）· Apify
