# 站点活动性筛选（已结束，结论有效） / Station event screening (finished, conclusion valid)

> **中文**：用日期修正后的人流，给 14 个站计算"同类日、同小时的中位数"基线，找出超过 1.3 倍的高峰小时，比较各站的活动信号强弱。**海浜幕張站最强**（43 个高峰日，最大 5.55 倍），所以后续研究以它为主。
>
> **English**: On the corrected crowd data of 14 stations, hours are compared with the median of the same day type and hour; hours ≥ 1.3× are counted. **Kaihin-Makuhari is by far the strongest** (43 peak days, max 5.55×), so it became the main station.

| 文件 / File | 说明 | Description |
|---|---|---|
| `station_event_screen.py` | 筛选脚本；按原位置写路径，重跑需把 `Crowd Data/` 的两个表放到旁边并改名为 `new_data_processed.csv`、`station_mapping.csv` | screening script; to rerun, put the two `Crowd Data/` tables next to it under those names |
| `station_event_screen.csv` | 每站结果：典型日峰值、高峰日数、峰值规模 | per-station result |
| `station_event_days.csv` | 每站每天的高峰小时 | per station-day |
