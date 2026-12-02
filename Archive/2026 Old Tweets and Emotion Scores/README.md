# 旧推文与打分（已归档） / Old tweets and scores (archived)

> **中文**：2026 年采集过但当前不用的推文、情绪打分和特征。当前只使用 A 方案（站名关键词）的推文，它们在根目录的 `Social Media Data/` 和 `Emotion Analyze Model/`。
>
> **English**: Tweets, scores and features collected in 2026 that are not in use. Only scheme A (station keyword) is active; it lives in the root `Social Media Data/` and `Emotion Analyze Model/`.

## 内容 / Contents

| 内容 / Item | 说明 | Description |
|---|---|---|
| `Social Media Data/tweets_*_station.json`, `input_*_station.json` | **第一次采集**（2026 夏秋，截至 10-20，旧的 v1 数据），两个活动站 | **first collection** (2026, up to 10-20), the two event stations |
| `Social Media Data/tweets_shinyokohama_venue.json`, `input_shinyokohama_venue.json` | 按场馆关键词重新采集的新横浜推文 | Shin-Yokohama re-collected with venue keywords |
| `Social Media Data/data_v3/*B.json, *C.json`, `data_v3_clean/`, `collection_v3/` | 第三次采集的 **B 方案（场馆名）、C 方案（地区+活动词）** 的原始、清洗后数据和查询配置 | third collection: raw, cleaned data and query configs of **scheme B (venue names)** and **C (area + event words)** |
| `Emotion Analyze Model/Data/` | 上述推文的情绪打分（`scores_*`）和旧特征表 `emotion_features_event.csv` | emotion scores of the above and an old feature table |
| `Emotion Analyze Model/build_emotion_features_event.py` | 第一次采集的特征脚本 | feature script for the first collection |
| `Social Media Data/make_apify_inputs.py`, `clean_v3.py`, `Emotion Analyze Model/score_tweets.py` | 支持 A、B、C 三种方案的**原版脚本副本**（现役版只留 A） | **original copies** supporting schemes A, B and C (the active versions keep only A) |

## 为什么不用 / Why not used

在 v3 对比中，B、C 方案没有显著改善，所以之后只用 A 方案。**注意：该对比使用的是日期错位的数据**，日期修正后没有重做 B、C。
In the v3 comparison B and C gave no significant improvement, so only A was used afterwards. **Note: that comparison used the shifted dates**; B and C were not redone after the date fix.

原始推文和打分很大且受平台条款限制，按 `.gitignore` 不进 git。若要恢复，把文件移回原位即可。
Raw tweets and scores are large and subject to platform terms, so they are git-ignored. To restore, move the files back.
