# 2026 情绪实验（日期修正后，已结束） / 2026 emotion experiments (corrected dates, finished)

> **中文**：人流日期修正后重做的情绪实验，使用海浜幕張与新横浜、逐步前推检验（测试 8、9、10 月）、10 个种子。结论：**情绪特征没有带来稳定的改善**。
>
> **English**: Emotion experiments redone after the date fix: Kaihin-Makuhari and Shin-Yokohama, walk-forward tests (Aug, Sep, Oct), 10 seeds. Conclusion: emotion features gave **no stable improvement**.

## 内容 / Contents

| 文件夹 / 文件 | 说明 | Description | 主要结果 / Main result |
|---|---|---|---|
| `Event Model v4/` | 提前 24 小时，推文方案 A（全部 / 精确匹配） | 24 h ahead, tweet scheme A (all / exact match) | 幕张活动日：polarity +4.4%、emotion8 +9.0%、both +6.4%（都变差，MAE） / all worse on Makuhari event days |
| `Event Model v4 horizon/` | 提前 1、3、6、12 小时（24 小时见 v4） | horizons 1, 3, 6, 12 h | 没有增益 / no gain |
| `Event Model v5 sameday/` | 同一天内的推文特征（不截断），提前 1、3 小时 | same-day, unclipped tweet features, 1 and 3 h ahead | 全部变差，只用推文量也变差 / worse everywhere, even tweet volume alone |
| `make_v4_experiments.py` | 生成 v4 数据的脚本（依赖已移走的文件） | built the v4 data (depends on moved files) | |
| `build_emotion_features_sameday.py` | v5 的特征脚本（原在 `Emotion Analyze Model/`） | feature script of v5 (was in `Emotion Analyze Model/`) | |

每个文件夹的 `RESULTS.md` 有完整结果。v4 各变体的 LSTM（`A_all`，模式 `off`）就是后来 `Baseline Model` 的 **L0**。

`RESULTS.md` in each folder has the full results. The LSTM of `A_all`, mode `off`, is what later became **L0** in `Baseline Model`.

`event_day_predictions_sig.csv`（逐种子预测）和 `processed_data.csv` 按 `.gitignore` 不进 git。 / Per-seed predictions and processed tables are git-ignored.
