# Graph xG - EDA (Phase 1)

- shots (open play): **1382**
- matches: **64**
- competitions: FIFA World Cup
- overall goal rate: **0.109** | mean StatsBomb xG: **0.098**

## Freeze-frame visibility
- players visible/shot: min 3, max 20, mean 14.1, median 14
- shots with a GK located: 100.0%

## Goal rate by distance band (StatsBomb units)
       shots  goal_rate  sb_xg
dband                         
0-6       50      0.440  0.431
6-12     314      0.191  0.164
12-18    366      0.126  0.105
18-24    309      0.049  0.053
24+      343      0.020  0.023

## StatsBomb xG calibration (sanity: predicted ≈ observed)
             shots  mean_pred  observed
xgband                                 
(0.0, 0.05]    656      0.028     0.026
(0.05, 0.1]    352      0.071     0.074
(0.1, 0.2]     192      0.138     0.188
(0.2, 0.4]     123      0.272     0.260
(0.4, 1.0]      59      0.557     0.661

figure -> C:\Users\007ja\Desktop\graph-xg\results\eda\eda_overview.png