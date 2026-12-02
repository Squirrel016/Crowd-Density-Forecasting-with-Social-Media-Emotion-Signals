# 2026 情绪实验（日期错位，已作废） / 2026 emotion experiments (shifted dates, INVALID)

> ❌ **中文**：这里的实验都使用**整体晚了 24 小时**的人流数据，所以"情绪特征改善预测"的结论是**泄漏造成的**，不能引用。修正后重做的结果见 `../2026 Emotion Experiments (corrected dates)/`。
>
> ❌ **English**: Every experiment here used crowd data that was **24 hours late**. The reported gains from emotion were **leakage** and must not be cited. The redone results are in `../2026 Emotion Experiments (corrected dates)/`.

## 错误是什么 / What was wrong

原始文件 `M月D日10時−11時` 的内容是**下载时刻之前的 24 小时**（前一天 11:00 至当天 10:00），旧的 `preprocess_new_data.py` 误当作之后的 24 小时，所以每一行都晚了 24 小时。2026-12-02 发现并修正。旧的错位数据表保留在 `new_data_processed_shifted_old.csv`。

The raw file `M月D日10時−11時` holds the **24 hours before the download** (previous day 11:00 to that day 10:00); the old `preprocess_new_data.py` treated it as the next 24 hours, so every row was 24 h late. Found and fixed on 2026-12-02; the old table is kept as `new_data_processed_shifted_old.csv`.

## 内容 / Contents

| 文件夹 / 文件 | 说明 | Description |
|---|---|---|
| `Event Model/` | 提前 1 小时的情绪实验 | 1-hour-ahead emotion experiment |
| `Event Model 24h/`, `Event Model 24h filtered/`, `Event Model 24h venue/` | 提前 24 小时的情绪实验：原始推文 / 过滤噪声 / 按场馆重新采集；曾报告过约 −15%（海浜幕張活动日） | 24-hour-ahead: raw tweets / noise-filtered / venue re-collection; once reported about −15 % on Makuhari event days |
| `Event Model v3/` | 六种推文方案（A/B/C × all/exact）的对比、旧的高峰日分析和组会页面 `group_meeting_A.html` | comparison of six tweet schemes, old peak-day analysis, group-meeting page |
| `make_event_subset.py`, `make_v3_experiments.py` | 生成上述实验数据的脚本（依赖已移走的表，运行会报错停止） | scripts that built the data; they depend on tables that moved, and stop with an error |
| `new_data_processed_shifted_old.csv` | 旧的错位人流表 | the old shifted crowd table |

`v3` 的 A 方案曾报告幕张 emotion8 约 −10.5%，修正日期后消失。
`v3` scheme A once reported about −10.5 % for emotion8 at Makuhari; it vanished after the date fix.

⚠️ claude.ai 上发布的组会页面同样使用这些作废结果。 / The group-meeting page published on claude.ai also shows these invalid results.
