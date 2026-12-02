# 2024 试点（已归档） / 2024 Pilot (archived)

> **中文**：研究试点阶段的全部内容：东京 4 站（池袋、日本桥、涩谷、新宿），2024-11-14 至 2024-12-16 的逐小时人流，**提前 1 小时**预测，并检验社交媒体情绪是否有帮助。不再用于当前实验。
>
> **English**: Everything from the pilot phase: 4 Tokyo stations (Ikebukuro, Nihonbashi, Shibuya, Shinjuku), hourly crowd from 2024-11-14 to 2024-12-16, **1-hour-ahead** prediction, and a test of whether social-media emotion helps. Not used by current experiments.

## 内容 / Contents

| 文件夹 / Folder | 说明 | Description |
|---|---|---|
| `Baseline Model/` | 无情绪的 LSTM 基准、人流数据、结果（有自己的 README） | Emotion-free LSTM baseline, crowd data, results (has its own README) |
| `Fusion Model/` | 在 LSTM 输入中加入情绪特征的融合模型及 4 种模式（off / polarity / emotion8 / both）的结果（有自己的 README） | LSTM with emotion features in the input; results of the 4 modes (own README) |
| `Social Media Data/` | 试点推文原始数据（`tweets_*.json`，不进 git）、Apify 查询配置（`input_*.json`）、采集脚本 `collect_tweets.py` | Pilot tweets (`tweets_*.json`, not in git), Apify query configs, collection script |
| `Emotion Analyze Model/` | 试点的情绪特征脚本 `build_emotion_features.py` 和 4 站的打分结果 `Data/`（不进 git） | Pilot feature script and the 4 stations' tweet scores in `Data/` (not in git) |

## 结论 / Findings

- 在通勤枢纽站，社交媒体情绪**没有**改善提前 1 小时的预测（详见 [`ORIGINAL_PROJECT_README.md`](ORIGINAL_PROJECT_README.md)，原来的项目首页）。 / At commuter hubs, emotion did **not** improve 1-hour-ahead prediction. (See `ORIGINAL_PROJECT_README.md`, the former project front page; its sections on the 2026 event experiments are outdated.)
- 后来发现试点人流日期**可能早一天**（周五、周六人流最低），未确认。 / The pilot crowd dates **may be one day early** (Fri/Sat lowest); unconfirmed.

## 运行注意 / Running

- `Fusion Model` 的 `../Emotion Analyze Model/Data/emotion_features.csv` 在这里仍然有效。 / Its relative path to `emotion_features.csv` still works here.
- 各 README 中提到的 `../Baseline Model/venv` 在归档后不存在；请用根目录 `Baseline Model/venv`。 / The `../Baseline Model/venv` named in these READMEs does not exist here; use the root `Baseline Model/venv`.
- `collect_tweets.py` 需要 Apify 凭据；不要直接重跑。 / Needs an Apify token; do not rerun.
