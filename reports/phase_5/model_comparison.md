# Phase 5 Validation Model Comparison & Bootstrap

| Model | 15m MAE | 30m MAE | 60m MAE | Mean MAE | Size (MB) | Full-Net Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **xgboost_p5** | **2.9298** | **3.4904** | **4.0435** | **3.4879** | 14.896 | 19.329 (cpu) |
| hist_gradient_boosting_p5 | 2.979 | 3.5939 | 4.2644 | 3.6124 | 0.527 | 30.676 (cpu) |
| graph_temporal_p5 (3-seed mean) | 3.0976 ± 0.0555 | 3.6692 ± 0.0725 | 4.5564 ± 0.0956 | 3.7744 | 0.269 | 1.397 (mps) |

## Paired Daily-Block Bootstrap (95% CI, 19 day blocks, 500 resamples)
| Horizon | Comparison (A - B) | Mean Diff | 95% CI | Significant |
| ---: | :--- | ---: | :--- | :---: |
| 15m | `xgboost_p5_vs_xgboost_p3` | -0.0195 | `[-0.0237, -0.0151]` | True |
| 15m | `xgboost_p5_vs_hgb_p5` | -0.0492 | `[-0.0617, -0.0353]` | True |
| 15m | `xgboost_p5_vs_persistence` | -0.4401 | `[-0.4876, -0.3820]` | True |
| 30m | `xgboost_p5_vs_xgboost_p3` | -0.0317 | `[-0.0410, -0.0209]` | True |
| 30m | `xgboost_p5_vs_hgb_p5` | -0.1035 | `[-0.1297, -0.0730]` | True |
| 30m | `xgboost_p5_vs_persistence` | -0.5467 | `[-0.6583, -0.3965]` | True |
| 60m | `xgboost_p5_vs_xgboost_p3` | -0.0823 | `[-0.1032, -0.0589]` | True |
| 60m | `xgboost_p5_vs_hgb_p5` | -0.2209 | `[-0.2789, -0.1538]` | True |
| 60m | `xgboost_p5_vs_persistence` | -1.0484 | `[-1.3472, -0.6669]` | True |
