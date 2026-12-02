# 基准模型的开发过程（步骤 1–6，已结束） / Baseline development (steps 1–6, finished)

> **中文**：从 v4 的 LSTM 出发，逐步做出并选定基准模型的全部过程。结论已用于冻结基准（根目录 `Baseline Model/`）。脚本依赖现役代码，**在这里不能直接运行**；要重跑请用 `git checkout 820e3af`（归档前的提交）。
>
> **English**: How the baseline was developed and chosen, starting from the v4 LSTM. Its outcome is the frozen baseline in the root `Baseline Model/`. The scripts need the active modules and **do not run here**; to rerun use `git checkout 820e3af` (the commit before archiving).

## 内容 / Contents

| 文件 / File | 说明 | Description |
|---|---|---|
| `calibrate_step1.py`, `CALIBRATION_step1.md` | 步骤 1：数据、折和评分与 v4 对齐 | step 1: data, folds and scoring match v4 |
| `FEATURES_step2.md` | 步骤 2：特征与防泄漏检查的结果（脚本现役，见 `Baseline Model/check_features.py`） | step 2: results of the feature and leakage checks (the script is active) |
| `run_lgbm_step3.py`, `Results/step3/` | 步骤 3：第一版 LightGBM（旧的交错验证） | step 3: first LightGBM (old interleaved validation) |
| `run_lgbm_step4_loss.py`, `Results/step4_loss/` | 步骤 4：L1 / L2 / Huber 损失对比 | step 4: loss comparison |
| `run_lgbm_step5_curve.py`, `Results/step5_curve/` | 步骤 5：曲线形状特征，未采用 | step 5: curve-shape features, not adopted |
| `run_step6_batch1.py` … `batch3.py`, `Results/step6_lstm/` | 步骤 6：训练边界修正、时序验证、**LSTM L0–L6 逐项对比**、与 LightGBM 的最终比较 | step 6: training boundary, chronological validation, **LSTM L0–L6 ladder**, final comparison |
| `model.py`, `baselines.py` | 试点留下的旧文件，现役代码不使用 | leftovers from the pilot, unused |

## LSTM 版本 / LSTM versions

| 版本 | 改动 | Change |
|---|---|---|
| L0 | v4 原样，只修正训练边界 | v4 unchanged, boundary corrected |
| L1 | 时序验证选轮数，再用全部已知数据重训 | epochs from chronological validation, then refit |
| L2 | 各站单独缩放 | one scale per station |
| L3 | 非线性输出头 | nonlinear head |
| L4 | 加入 LightGBM 的 15 个特征 | + the 15 LightGBM features |
| L5 | 损失改为 L1 | L1 loss |
| L6 | 改为预测残差 | residual target |

按验证误差选择的结论：LightGBM 残差为主，L6 为对照。完整表格见 `Results/step6_lstm/batch3_features/RESULTS_batch3.md`。
Outcome by validation error: LightGBM residual as main model, L6 as control. Full tables in the file above.

**注意 / Note**：按天的配对检验不含训练随机性，LSTM 的结论需同时看种子检验。 / Day-level paired tests ignore training randomness; LSTM conclusions need the seed-level test too.
