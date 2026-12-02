# 2024 试点：基准模型（已归档） / 2024 Pilot: Baseline Model (archived)

> **中文**：本文件夹保存研究**试点阶段**的人流预测基准模型（CrowdLSTM）及其数据和结果。它已不再用于当前实验，仅作为研究记录保留。2026-12-02 从 `Baseline Model/` 移入此处。
>
> **English**: This folder keeps the crowd-forecasting baseline (CrowdLSTM) from the **pilot phase** of the research, together with its data and results. It is no longer used by current experiments and is kept only as a research record. Moved here from `Baseline Model/` on 2026-12-02.

---

## 1. 这是什么 / What this is

**中文**
- **研究对象**：东京 4 个中心车站周边的人流：池袋、日本桥、涩谷、新宿（`station_name` 0–3，按字母顺序编码）。
- **数据期间**：2024-11-14 04:00 至 2024-12-16 22:00，逐小时。
- **任务**：用过去 24 小时的人流，**提前 1 小时**预测下一小时的人流。
- **作用**：作为后续"加入社交媒体情绪"实验（见 `Archive/2024 Pilot/` 中的 Fusion Model）的对照基准。

**English**
- **Target**: hourly crowd counts around 4 central Tokyo stations: Ikebukuro, Nihonbashi, Shibuya, Shinjuku (`station_name` 0–3, alphabetical encoding).
- **Period**: 2024-11-14 04:00 to 2024-12-16 22:00, hourly.
- **Task**: predict the **next hour** (1-hour-ahead) from the previous 24 hours of crowd data.
- **Role**: the no-emotion reference for the pilot's social-media-emotion experiment (the Fusion Model under `Archive/2024 Pilot/`).

## 2. 文件说明 / Contents

| 文件 / File | 中文说明 | English |
|---|---|---|
| `data.csv` | 原始人流数据（站点、日期、小时、人数） | Raw crowd data (station, date, hour, population) |
| `preprocess.py` | 合并日期和小时，线性插补缺失值；连续缺失超过 3 小时的插补行标记为 `is_fake` | Merges date + hour, linearly interpolates gaps; rows from gaps longer than 3 h are flagged `is_fake` |
| `processed_data.csv` | 预处理后的数据（`preprocess.py` 的输出） | Preprocessed table (output of `preprocess.py`) |
| `dataset.py` | 滑动窗口数据集：24 小时输入 → 下一小时；按时间 70/15/15 切分训练、验证、测试 | Sliding-window dataset: 24 h → next hour; chronological 70/15/15 train/val/test split |
| `model.py` | CrowdLSTM：2 层 LSTM（隐藏层 64）+ 站点嵌入 + 目标时刻的时间编码 | CrowdLSTM: 2-layer LSTM (hidden 64) + station embedding + target-hour time encoding |
| `train.py` | 训练与评估（10 个种子，Huber 损失，Adam 0.001，批次 32，50 轮，**按验证集挑选最佳轮次**） | Training & evaluation (10 seeds, Huber loss, Adam 1e-3, batch 32, 50 epochs, **best epoch selected on validation**) |
| `baselines.py` | 对照方法：持续法 (t-1)、季节朴素法 (t-24)、Ridge、LightGBM | Reference methods: persistence (t-1), seasonal naive (t-24), Ridge, LightGBM |
| `eval_train.py` | 训练集上的评估 | Evaluation on the training split |
| `scaling.py`, `time_encoding.py` | 归一化（只用训练集拟合）和周期时间编码 | Scaling (fit on train only) and cyclic time encoding |
| `best_model.pth` | 训练得到的最佳模型权重 | Trained best-model weights |
| `Result_MMDD_HHMM/` | 各次 10 种子实验的结果（报告、逐次指标、图表）；`Result_0623_2256` 为最后一次 | Results of each 10-seed run (report, per-run metrics, figures); `Result_0623_2256` is the latest |
| `Result/_baseline_test/` | 早期测试留下的归一化器文件 | Scaler file left from an early test run |
| `requirements.txt`, `.vscode/` | 依赖清单与编辑器设置（副本） | Dependency list and editor setting (copies) |

> **注 / Note**：`model.py`、`baselines.py`、`scaling.py`、`time_encoding.py`、`requirements.txt` 和 `.vscode/` 是从现役的 `Baseline Model/` **复制**来的副本，用于让本文件夹能独立运行。
> These files are **copies** from the active `Baseline Model/` so that this folder runs on its own.

## 3. 主要结果 / Key results（`Result_0623_2256`，测试集 / test set，10 seeds）

| 方法 / Method | MAE | MAPE | R² |
|---|---|---|---|
| CrowdLSTM | 1089.7 ± 144.8 | 7.95% | 0.992 |
| Persistence (t-1) | 3679.1 | 24.72% | 0.922 |
| Seasonal naive (t-24) | 3254.0 | 14.43% | 0.844 |
| Ridge (lag features) | 1114.1 | 8.32% | 0.991 |
| **LightGBM (lag features)** | **726.7 ± 15.3** | **4.93%** | **0.996** |

**中文**：在试点中，**LightGBM 明显优于 CrowdLSTM**，Ridge 与 CrowdLSTM 相当。
**English**: In the pilot, **LightGBM clearly outperformed CrowdLSTM**, and Ridge was on par with it.

## 4. 已知问题 / Known issues

**中文**
- **日期可能早了一天（未确认）**：2026-12-02 检查星期规律时发现，日本桥（办公区）的人流在标注为**周五、周六**的日子最低，而不是周六、周日，涩谷、新宿也有类似模式。这表明 `data.csv` 的日期可能整体**早了一天**。由于原始数据的日期定义尚未确认，也缺少活动日程做交叉验证，目前只是推测。若属实，依赖星期几的结论需谨慎引用。
- **数据量小**：约 33 天，其中有插补的时段。

**English**
- **Dates may be one day early (unconfirmed)**: a weekday-pattern check on 2026-12-02 found that Nihonbashi (an office district) is lowest on days labelled **Fri/Sat** rather than Sat/Sun, and Shibuya and Shinjuku show the same pattern. This suggests the dates in `data.csv` may be shifted **one day early**. The date definition of the raw data has not been confirmed and no event calendar is available for cross-checking, so this remains a hypothesis. If true, conclusions that rely on day-of-week should be cited with care.
- **Small dataset**: about 33 days, including interpolated hours.

## 5. 与当前研究的关系 / Relation to the current work

**中文**
- 当前研究已改用 2026 年 7–11 月、14 个车站的新数据，重点是活动驱动型车站海浜幕张。
- 当前实验的 LSTM 结构沿用本文件夹的 `model.py`，但训练流程改成了滚动时间切分，并且（截至 2026-12-02）**去掉了按验证集挑选最佳轮次**这一步，这是后续优化基准模型时需要恢复的内容。

**English**
- The current work uses new 2026 data (Jul–Nov, 14 stations) and focuses on the event-driven Kaihin-Makuhari station.
- The current LSTM keeps the architecture from this folder's `model.py`, but uses walk-forward folds and (as of 2026-12-02) **dropped the validation-based best-epoch selection**. This step should be restored when the baseline is improved.

## 6. 如何运行 / How to run

```powershell
cd "Archive\2024 Pilot\Baseline Model"
& "..\..\..\Baseline Model\venv\Scripts\python.exe" train.py
```

**中文**：Python 环境仍在现役的 `Baseline Model/venv` 中。重新运行会在本文件夹生成新的 `Result_*` 和 `best_model.pth`。
**English**: the Python environment lives in the active `Baseline Model/venv`. Running again writes a new `Result_*` folder and overwrites `best_model.pth` here.
