# Step 5: curve-shape features (LightGBM, L1 residual, H = 24 h)

- V0 reproduces step 4: **True**
- leakage check, changed/checked: V0 none 0/100, V1 near 0/100, V2 full 0/100, V3 ratio 0/100
- picked by training-period CV: Aug -> V0 none, Sep -> V0 none, Oct -> V1 near

## Training-period CV (the only basis for the choice)

| fold | variant | features | CV MAE | CV high hours | OOF MK | OOF MK high | OOF SY | OOF SY high |
|---|---|---|---|---|---|---|---|---|
| Aug | V0 none | 15 | 538.2 | 1338.2 | 531.9 | 1432.2 | 614.5 | 1845.3 |
| Aug | V1 near | 19 | 545.8 | 1378.7 | 544.7 | 1468.4 | 623.7 | 1827.3 |
| Aug | V2 full | 38 | 551.6 | 1371.8 | 552.5 | 1466.0 | 641.8 | 1702.5 |
| Aug | V3 ratio | 38 | 544.7 | 1393.5 | 524.2 | 1513.8 | 630.2 | 1953.6 |
| Sep | V0 none | 15 | 536.6 | 1300.1 | 529.9 | 1211.2 | 588.9 | 1797.3 |
| Sep | V1 near | 19 | 539.3 | 1310.4 | 535.6 | 1245.0 | 598.2 | 1821.8 |
| Sep | V2 full | 38 | 545.1 | 1316.6 | 538.2 | 1256.0 | 626.2 | 1827.8 |
| Sep | V3 ratio | 38 | 553.5 | 1342.3 | 527.3 | 1299.3 | 627.3 | 1898.6 |
| Oct | V0 none | 15 | 541.6 | 1501.6 | 595.8 | 1514.2 | 536.3 | 1849.5 |
| Oct | V1 near | 19 | 543.7 | 1495.5 | 595.3 | 1525.7 | 541.2 | 1835.1 |
| Oct | V2 full | 38 | 546.5 | 1496.3 | 594.0 | 1524.0 | 537.0 | 1884.1 |
| Oct | V3 ratio | 38 | 546.7 | 1515.0 | 592.7 | 1539.5 | 542.0 | 1896.8 |

## Test: Kaihin-Makuhari

| model | all days: MAE / RMSE / peak under | peak days (hourly): MAE / RMSE / peak under | evening 17-23h, peak days: MAE / RMSE / peak under | non-peak days (hourly): MAE / RMSE / peak under |
|---|---|---|---|---|
| V0 none | 567 / 1050 / +0.9% | 936 / 1575 / +15.9% | 1297 / 1941 / +16.7% | 397 / 684 / -5.9% |
| V1 near | 558 / 1039 / +1.3% | 915 / 1566 / +16.0% | 1277 / 1941 / +16.5% | 394 / 670 / -5.5% |
| V2 full | 563 / 1046 / +1.0% | 921 / 1562 / +15.8% | 1322 / 1979 / +16.9% | 399 / 688 / -5.9% |
| V3 ratio | 551 / 1025 / +1.6% | 919 / 1557 / +16.1% | 1330 / 1989 / +17.4% | 381 / 646 / -5.1% |
| rule-selected | 568 / 1048 / +1.1% | 936 / 1576 / +15.9% | 1300 / 1944 / +16.7% | 399 / 678 / -5.7% |
| LSTM v4 (10 seeds) | 578 / 983 / +0.3% | 816 / 1365 / +13.6% | 1126 / 1754 / +11.8% | 468 / 742 / -5.8% |
| historical median | 554 / 1068 / +1.6% | 967 / 1651 / +15.7% | 1379 / 2114 / +18.5% | 363 / 640 / -5.0% |

## Test: Shin-Yokohama

| model | all days: MAE / RMSE / peak under | peak days (hourly): MAE / RMSE / peak under | evening 17-23h, peak days: MAE / RMSE / peak under | non-peak days (hourly): MAE / RMSE / peak under |
|---|---|---|---|---|
| V0 none | 505 / 892 / +3.8% | 943 / 1399 / +20.9% | 1251 / 1619 / +18.8% | 474 / 846 / +2.6% |
| V1 near | 501 / 890 / +3.7% | 960 / 1430 / +21.9% | 1244 / 1599 / +19.3% | 469 / 840 / +2.4% |
| V2 full | 498 / 880 / +4.0% | 978 / 1447 / +22.5% | 1259 / 1606 / +19.1% | 464 / 826 / +2.7% |
| V3 ratio | 513 / 898 / +4.2% | 972 / 1430 / +22.3% | 1258 / 1616 / +18.1% | 481 / 848 / +2.9% |
| rule-selected | 504 / 893 / +4.0% | 963 / 1434 / +22.0% | 1246 / 1601 / +19.3% | 472 / 842 / +2.7% |
| LSTM v4 (10 seeds) | 717 / 1225 / -1.8% | 887 / 1326 / +11.4% | 902 / 1352 / +6.6% | 705 / 1218 / -2.7% |
| historical median | 612 / 1024 / -1.5% | 914 / 1342 / +20.8% | 1167 / 1566 / +16.8% | 591 / 999 / -3.0% |

## Day-level paired tests (two-sided p)

| station | days | A | B | MAE A | MAE B | delta | p (t) | p (Wilcoxon) | days A better |
|---|---|---|---|---|---|---|---|---|---|
| Kaihin-Makuhari | all (92) | rule-selected | V0 none | 568.3 | 566.6 | +0.3% | 0.565 | 0.196 | 12/92 |
| Kaihin-Makuhari | hourly peak (29) | rule-selected | V0 none | 935.7 | 935.6 | +0.0% | 0.974 | 1.000 | 2/29 |
| Kaihin-Makuhari | all (92) | V1 near | V0 none | 558.3 | 566.6 | -1.5% | 0.031 | 0.028 | 56/92 |
| Kaihin-Makuhari | hourly peak (29) | V1 near | V0 none | 915.4 | 935.6 | -2.2% | 0.006 | 0.003 | 23/29 |
| Kaihin-Makuhari | all (92) | V2 full | V0 none | 563.4 | 566.6 | -0.6% | 0.492 | 0.506 | 48/92 |
| Kaihin-Makuhari | hourly peak (29) | V2 full | V0 none | 920.8 | 935.6 | -1.6% | 0.143 | 0.126 | 18/29 |
| Kaihin-Makuhari | all (92) | V3 ratio | V0 none | 550.6 | 566.6 | -2.8% | 0.057 | 0.302 | 47/92 |
| Kaihin-Makuhari | hourly peak (29) | V3 ratio | V0 none | 918.8 | 935.6 | -1.8% | 0.332 | 0.442 | 16/29 |
| Kaihin-Makuhari | all (92) | rule-selected | LSTM v4 (10 seeds) | 568.3 | 577.8 | -1.6% | 0.663 | 0.104 | 56/92 |
| Kaihin-Makuhari | hourly peak (29) | rule-selected | LSTM v4 (10 seeds) | 935.7 | 815.7 | +14.7% | 0.010 | 0.031 | 9/29 |
| Kaihin-Makuhari | all (92) | V0 none | LSTM v4 (10 seeds) | 566.6 | 577.8 | -1.9% | 0.612 | 0.084 | 59/92 |
| Kaihin-Makuhari | hourly peak (29) | V0 none | LSTM v4 (10 seeds) | 935.6 | 815.7 | +14.7% | 0.010 | 0.033 | 9/29 |
| Shin-Yokohama | all (92) | rule-selected | V0 none | 504.0 | 504.8 | -0.2% | 0.818 | 0.953 | 15/92 |
| Shin-Yokohama | hourly peak (6) | rule-selected | V0 none | 963.3 | 942.9 | +2.2% | 0.147 | 0.250 | 1/6 |
| Shin-Yokohama | all (92) | V1 near | V0 none | 501.3 | 504.8 | -0.7% | 0.387 | 0.370 | 51/92 |
| Shin-Yokohama | hourly peak (6) | V1 near | V0 none | 960.5 | 942.9 | +1.9% | 0.290 | 0.312 | 2/6 |
| Shin-Yokohama | all (92) | V2 full | V0 none | 497.5 | 504.8 | -1.4% | 0.196 | 0.085 | 53/92 |
| Shin-Yokohama | hourly peak (6) | V2 full | V0 none | 977.6 | 942.9 | +3.7% | 0.376 | 0.438 | 2/6 |
| Shin-Yokohama | all (92) | V3 ratio | V0 none | 512.6 | 504.8 | +1.5% | 0.401 | 0.309 | 41/92 |
| Shin-Yokohama | hourly peak (6) | V3 ratio | V0 none | 971.7 | 942.9 | +3.1% | 0.432 | 0.312 | 1/6 |
| Shin-Yokohama | all (92) | rule-selected | LSTM v4 (10 seeds) | 504.0 | 717.2 | -29.7% | 0.000 | 0.000 | 76/92 |
| Shin-Yokohama | hourly peak (6) | rule-selected | LSTM v4 (10 seeds) | 963.3 | 886.9 | +8.6% | 0.491 | 1.000 | 4/6 |
| Shin-Yokohama | all (92) | V0 none | LSTM v4 (10 seeds) | 504.8 | 717.2 | -29.6% | 0.000 | 0.000 | 75/92 |
| Shin-Yokohama | hourly peak (6) | V0 none | LSTM v4 (10 seeds) | 942.9 | 886.9 | +6.3% | 0.619 | 1.000 | 4/6 |