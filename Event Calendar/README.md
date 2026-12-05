# 活动日程（海浜幕張）/ Event calendar (Kaihin-Makuhari)

海浜幕張站周边场馆的活动日程，用于 24 小时后的人流预测。所有记录都有官方来源 URL 和访问日期。
Event calendar of the venues around Kaihin-Makuhari station for 24 h-ahead crowd forecasting. Every record has an official source URL and an access date.

## 范围与收录规则 / Scope and inclusion rules（2026-12-04 固定）

- **地点**：海浜幕張站步行范围内、可能聚集大量人流的场所：ZOZOマリンスタジアム、幕張メッセ（国際展示場、幕張イベントホール、国際会議場）、幕張海浜公園。
- **期间**：2026-06-01 至 2026-11-30。
- **来源**：只用官方来源（场馆、主办方、政府）。第三方网站和新闻只作为第二来源，用来确认活动确实举行。
- **规则**：下面这些来源中列出的活动全部收录，**不看人流数据**，不因为某天人多才去找那天的活动。

Venues within walking distance of the station; 2026-06-01..11-30; official sources only (venue, organizer, government); every event listed by these sources is included, independent of the crowd data.

## 文件 / Files

| 文件 | 内容 | 来源 | 获取方式 | 访问日期 |
|---|---|---|---|---|
| `zozo_marine_games_2026.csv` | ZOZO 球场的罗德一军主场比赛，52 场（6/9–10/6） | NPB 官方赛程 `https://npb.jp/games/2026/schedule_MM_detail.html` | `fetch_makuhari_events.py` | 2026-12-02 |
| `makuhari_messe_events_2026.csv` | 幕张メッセ的活动，212 个 | 官网日历 `https://www.m-messe.co.jp/event/?month=YYYYMM&page=N` 及各活动详情页 | `fetch_makuhari_events.py` | 2026-12-02 |
| `supplementary_events_2026.csv` | 上面两个来源以外的活动，8 条 | 各活动的官方页面（见下表） | 手工，逐条在官方页面核实 | 2026-12-04 |
| `messe_halls_supplement_2026.csv` | 展览馆官网没写展示厅号的活动，按展览馆页面链接的主办方官网补充的厅号（东京游戏展 1–11 号厅；UNISON SQUARE GARDEN 官网也没写，仍为不明） | 主办方官网 | 手工，逐条核实 | 2026-12-04 |
| `zozo_marine_other_events_2026.csv` | 旧的手工记录，2 条（第三方网站和新闻） | — | **已被 `supplementary_events_2026.csv` 取代，不再使用**，原样保留。第一条的链接 `15408,html` 应为 `15408.html` | 2026-12-02 |
| `fetch_makuhari_events.py` | NPB 和幕张メッセ的抓取脚本 | | | |
| `snapshot_sources.py` | 保存所有来源网页的原始快照，并与 12-02 的 CSV 对比 | | | |
| `snapshots/` | 原始网页快照和访问记录（**git 忽略，只在本地**） | | | |

## 补充的活动 / Supplementary events（`supplementary_events_2026.csv`）

| 日期 | 场所 | 活动 | 官方来源 |
|---|---|---|---|
| 7/4 | ZOZO | 全国高中棒球千叶大会 开幕式（10:00） | 千葉県高等学校野球連盟 行事予定 `https://chbf.or.jp/calendar-20261-20273` |
| 7/24 | ZOZO | 同 半决赛 | 同上 |
| 7/26 | ZOZO | 同 决赛 | 同上 |
| 8/1 | 幕张海浜公园、幕张メッセ停车场 | 幕張ビーチ花火フェスタ2026（19:30–20:30） | 千叶市 `https://www.city.chiba.jp/keizainosei/keizai/kanko/2025_chiba_hanabi.html` |
| 8/14–16 | ZOZO、幕张メッセ | SUMMER SONIC 2026（开场 9:00，开演 11:00） | 主办方 `https://www.summersonic.com/info/tokyo/` |
| 9/5–6 | ZOZO | ONE OK ROCK DETOX JAPAN TOUR FINAL 2026 | 官方 `https://www.oneokrock.com/jp/past-tour/`（无时间）；新闻确认举行 |
| 11/22 | ZOZO | MARINES FAN FEST 2026（开场 9:30，开始 11:00） | 球团 `https://www.marines.co.jp/event/2026/fanfest/` |
| 11/23 | ZOZO | マリーンズスペシャルゲーム2026（OB 赛，开场 10:00，开赛 13:00） | 球团 `https://www.marines.co.jp/event/2026/specialgame/` |

SUMMER SONIC 的幕张メッセ部分也在 `makuhari_messe_events_2026.csv`（id 8899）里，做特征时不要重复计算。

**发现过程（如实记录）**：花火大会是 2026-12-04 对照幕张高峰日时发现缺失的。之后按上面的规则，系统检查了 ZOZO 球场（球场日历、主办方、高中棒球联盟）和海浜公园的官方来源，补充了其余 7 条。论文中应如实说明这一点。

## 预测时能用和不能用的字段 / What may be used 24 h ahead

- **能用**（事前数周到数月公布）：日期、开场和开始时间、场所、类别、使用的展示厅、对象和票价。
- **不能用**（当天或事后才知道）：
  - `zozo_marine_games_2026.csv` 的 `status`（中止）和 `raw` 里的比分；
  - 幕张メッセ标题里事后加的“中止”标记（`東京ゲームショウ2026 【9月21日開催中止】`、`2026千葉県私学フェア【開催中止】`）；
  - 花火大会的恶劣天气决定（当天 9:00 公布）；
  - 入场人数。
- **规则**：所有活动一律按原定计划视为举行。

## 已知缺口 / Known gaps

- **幕张イベントホール**：官网日历半年只有 2 条，可能不全；没有找到其他官方列表。
- **ZOZO 的非棒球活动**：球场官方日历 6–10 月没有列出任何非棒球活动（连 SUMMER SONIC 和 ONE OK ROCK 也没有），所以只能靠主办方官网补充。补充时用的是网络搜索，小型活动可能有遗漏。
- **幕张海浜公园**：千叶县的公园页面拒绝自动访问（403/404），只收录了千叶市官网的花火大会。
- **不单独记录**：罗德比赛日的附加活动（BLACK SUMMER WEEK、赛后派对、球场烟火）视为比赛的一部分；二军比赛没有查。
- **规模**：官方都没有入场人数。花火大会只有预约席位数：海滩 6,500、幕张メッセ停车场 24,000、一般 10,000。

## 使用条款 / Terms of use（2026-12-04 查阅，不是法律意见）

- `npb.jp`：没有 robots.txt；每页底部写明禁止二次利用和擅自转载所载信息。
- `m-messe.co.jp`：没有 robots.txt；サイトポリシー（`https://www.m-messe.co.jp/agreement/`）第 3 条禁止未经许可的二次使用，第 5 条禁止未经许可的营利使用。
- 本研究只把日期、时间、类别等事实用作模型特征，论文中只报告汇总结果。原始网页只保存在本地，不公开；仓库是私有的。**需与指导教授确认。**

## 快照 / Snapshot

**2026-12-04**：`snapshots/2026-12-04/`，共 257 页（11 MB）。`manifest.csv` 记录每页的 URL、访问时间（JST）、HTTP 状态、大小和 SHA-256。

- NPB 和幕张メッセ的网页用同一个解析程序重新解析，结果与 2026-12-02 的两个 CSV **完全一致**（52 场比赛，212 个活动）。也就是说，两天之间网页没有变化，CSV 可以追溯到这份快照。
- 补充活动的所有来源页面、两个旧的第三方来源、球场日历、两个网站的使用条款页面都已保存。
- 只有千叶县海浜公园的页面返回 403（拒绝访问），也记录在 manifest 里。

## 运行 / Running（在仓库根目录 / from the repo root）

```powershell
& "Baseline Model/venv/Scripts/python.exe" "Event Calendar/snapshot_sources.py"
```

`fetch_makuhari_events.py` 会**覆盖**两个 CSV，不要随意重跑；要检查网页是否变化，用 `snapshot_sources.py`，它不改任何已有文件。
`fetch_makuhari_events.py` overwrites the two CSVs; use `snapshot_sources.py` to check for changes instead.
