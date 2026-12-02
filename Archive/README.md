# 归档 / Archive

> **中文**：这里存放已经结束、过时或不再使用的内容，仅作为研究记录保留，不参与当前实验。每个文件夹内有自己的 README，说明它是什么、结论是否仍然有效。现役内容都在仓库根目录的其他文件夹里。
>
> **English**: Everything here is finished, outdated or no longer used. It is kept only as a research record and takes no part in current experiments. Each folder has its own README saying what it is and whether its conclusions still hold. Active work lives in the other top-level folders.

整理日期 / Archived on: 2026-12-02

| 文件夹 / Folder | 内容 | Contents | 结论有效性 / Validity |
|---|---|---|---|
| [`2024 Pilot/`](2024%20Pilot/) | 2024 年试点：东京 4 站，提前 1 小时，情绪融合实验 | 2024 pilot: 4 Tokyo stations, 1-hour-ahead, emotion fusion | 试点自身结论有效；日期可能早一天（未确认） / valid as a pilot; dates may be one day early (unconfirmed) |
| [`2026 Emotion Experiments (shifted dates, invalid)/`](2026%20Emotion%20Experiments%20%28shifted%20dates,%20invalid%29/) | 2026 年情绪实验（错位数据） | 2026 emotion experiments on shifted data | ❌ **作废**：人流整体晚 24 小时，情绪增益是泄漏 / **invalid**: crowd data 24 h late, the emotion gain was leakage |
| [`2026 Emotion Experiments (corrected dates)/`](2026%20Emotion%20Experiments%20%28corrected%20dates%29/) | 日期修正后的情绪实验 | emotion experiments after the date fix | ✅ 有效：**没有增益** / valid: **no gain** |
| [`2026 Baseline Development/`](2026%20Baseline%20Development/) | 基准模型的开发过程（步骤 1–6，含 L0–L6 对比） | development of the baseline (steps 1–6, including the L0–L6 ladder) | ✅ 有效：已用来选定并冻结基准 / valid: used to choose and freeze the baseline |
| [`2026 Station Screening/`](2026%20Station%20Screening/) | 14 个站的活动性筛选 | event-activity screen over 14 stations | ✅ 有效：海浜幕張最强 / valid: Kaihin-Makuhari is by far the strongest |
| [`2026 Old Tweets and Emotion Scores/`](2026%20Old%20Tweets%20and%20Emotion%20Scores/) | 已不用的推文和打分（第一次采集、B/C 方案） | unused tweets and scores (first collection, schemes B and C) | 备用原始材料 / raw material kept as spare |

**注意 / Note**
- 归档脚本中的相对路径按原位置编写，多数不能直接运行；需要重跑时请用 git 回到对应的提交。 / Archived scripts use relative paths of their old location; most do not run as they are. To rerun, check out the matching commit.
- 大数据（推文、打分、人流表）按 `.gitignore` 不进 git，只在本机。 / Large data (tweets, scores, crowd tables) is git-ignored and exists only on this machine.
