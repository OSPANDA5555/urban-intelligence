# Phase 5 Final Model Selection (Frozen at Test Gate)

- **Selected winner (mechanical rule):** **`xgboost_p5`** (mean validation MAE **`3.4879`**)
- **Best overall accuracy:** `xgboost_p5` (statistically beats `xgboost_p3`, `hist_gradient_boosting_p5`, and `persistence` at every horizon)
- **Smallest & fastest full-network inference:** `graph_temporal_p5` (`0.269 MB`, `1.397 ms` median on `mps`); smallest CPU tree model: `hist_gradient_boosting_p5` (`0.527 MB`)
- **Frozen selection SHA-256:** `6cfce491965bced867ada65973ff296b293f532b7696bf117e26974d400d277b`
- **Single-model-across-horizons policy:** `xgboost_p5` wins at all 3 horizons (`15, 30, 60` min) — no mixed-architecture serving needed.

## Test-Set Gate Status
**STOPPED AT TEST GATE** — awaiting explicit user `"approved"` before running one-shot Phase 5 test evaluation.
