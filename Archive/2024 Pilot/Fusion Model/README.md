# Fusion Model

社交媒体情绪特征 + 人群拥挤度预测（CrowdLSTM）的融合模型。

结构是基准模型的一份拷贝，额外加了一个 `--emotion-mode` 开关：关掉时逐字节等价于
`Baseline Model`（对照组），打开时把逐小时情绪特征拼进 LSTM 的 24 小时输入窗。

## 依赖

- 复用 `../Baseline Model/venv`（无需单独建环境）
- 情绪特征来自 `../Emotion Analyze Model/Data/emotion_features.csv`
  （由 `score_tweets.py` → `build_emotion_features.py` 生成）

## 怎么跑

在本目录（`Fusion Model/`）下打开终端。`eval_train.py` = 10 个种子跑完取均值±标准差；
`train.py` = 单次训练（快速验证用）。默认 epoch=50。

```powershell
# 完整实验（10 seeds，取平均）——四个消融条件各跑一次
& "..\Baseline Model\venv\Scripts\python.exe" eval_train.py --emotion-mode off
& "..\Baseline Model\venv\Scripts\python.exe" eval_train.py --emotion-mode polarity
& "..\Baseline Model\venv\Scripts\python.exe" eval_train.py --emotion-mode emotion8
& "..\Baseline Model\venv\Scripts\python.exe" eval_train.py --emotion-mode both

# 只想单次快速看看
& "..\Baseline Model\venv\Scripts\python.exe" train.py --emotion-mode emotion8
```

不带 `--emotion-mode` 时默认为 `off`。

## 四种模式

| 模式 | 输入维度 | 含义 |
|---|---|---|
| `off` | 5 | 纯基准（无情绪），= Baseline Model |
| `polarity` | 8 | 基准 + 极性(1) + 推文量 + has_tweet 标志 |
| `emotion8` | 15 | 基准 + 8 情绪 + 推文量 + has_tweet 标志 |
| `both` | 16 | 基准 + 极性 + 8 情绪 + 推文量 + has_tweet 标志 |

情绪特征只加进「过去 24 小时输入窗」，目标小时只保留时间编码，**不含情绪 → 避免用未来信息（数据泄漏）**。

## 输出

每次运行生成 `Result_<模式>_<月日>_<时分>/`（如 `Result_emotion8_0708_1600/`），
互不覆盖。内含：

- `final_report.txt` — 主报告（均值±标准差），看第 2 节 MAE/RMSE/MAPE
- `aggregate_summary.csv` — 聚合指标
- `result_run_1..10.csv` — 每个种子的明细
- `hourly_mape_comparison.png` / `stability_index_rmse_mae.png`

## 怎么比

对比四个 `final_report.txt` 里 test set 的 MAE / RMSE / MAPE：
若带情绪的模式比 `off` 更低，说明情绪特征有效。
