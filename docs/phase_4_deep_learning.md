# Urban Intelligence — Phase 4 Deep Learning & Spatio-Temporal Models

## 1. Objective & Data Pipeline

Phase 4 trains real PyTorch neural networks on the **METR-LA** Phase 2 processed tensors (`fingerprint: 96ae38e88975bda736b80ca2a2d4902a17e03a476d786c3de81d9df5d01f6b21`) using Apple Silicon **MPS** (`torch==2.16.0`).

- **PyTorch Dataset (`TrafficTorchDataset`):** Wraps Phase 2 `TrafficWindowDataset` on the fly with `num_workers=0`, replacing `NaN`/`inf` input entries with `0.0` (while the observed-mask channel signals missingness).
- **Tensor shapes:** inputs `(B, 12, 207, 6)`, targets `(B, 12, 207)`, target mask `(B, 12, 207)`.
- **Loss & metrics:** Masked Huber loss (`delta=1.0`) in normalized space during training; masked MAE/RMSE/R²/MAPE (≥ 5.0) computed in **original speed units** after inverse-transforming with `scaler.json`.
- **Single multi-horizon head:** Predicts all 12 steps (`60 min`), reading `15 min` (step 3), `30 min` (step 6), and `60 min` (step 12).

## 2. Safe Adjacency Loading (`adj_mx.pkl` → `adj_mx.npz`)

- SHA-256 of `data/raw/sensor_graph/adj_mx.pkl` verified against Phase 1 (`a35687c6e15aa228dc45027b0ed2a0ea0f4ec78f573deb992c595092d12f61b3`).
- Inspected to invoke only **3 NumPy globals**: `numpy.core.multiarray._reconstruct`, `numpy.dtype`, `numpy.ndarray`.
- Loaded **once** through `RestrictedAdjacencyUnpickler` (`encoding="latin1"`), converted immediately to `data/raw/sensor_graph/adj_mx.npz` (`sha256: 72865d23e4347989f028bab9e61e54bad62dfd3221a24596868be7ca943f389f`).
- Subsequent loads strictly use `np.load(..., allow_pickle=False)`.
- Validated: square `[207, 207]`, finite non-negative weights (`[0.0, 1.0]`), `1,722` nonzero entries (density `0.040188`), **exact 207/207 sensor ID order match** with Phase 2 `sensor_ids.json`.

## 3. Architectures & Selected Configurations

- **Model A (`TrafficLSTM`):** Shared-weight LSTM across sensors (no sensor embedding). Selected `64×2, dropout=0.2` (`52,492` params).
- **Model B (`TrafficGRU`):** Shared-weight GRU across sensors (no sensor embedding; **no-graph ablation** for Model C). Selected `64×2, dropout=0.2` (`39,564` params).
- **Model C (`GraphTemporalGRU`):** Fixed non-trainable random-walk normalized adjacency buffer with self-loops → dense graph convolution at each timestep → shared-weight GRU. Selected `64×1, dropout=0.0` (`26,572` params).

## 4. Sanity Checks & Compute Budget

- **Tiny-batch overfit (4 samples, 80 steps, `lr=0.01`):**
  - `LSTM-64x1`: `0.804512 → 0.159347`
  - `GRU-64x1`: `0.826713 → 0.155314`
  - `GraphGRU-64x1`: `0.842206 → 0.141181`
- **1-epoch MPS benchmark (`train_stride=3, val_stride=2`):**
  - `LSTM-64x1`: `10.08s` (`val_loss=0.126547`)
  - `GRU-64x1`: `9.62s` (`val_loss=0.125413`)
  - `GraphGRU-64x1`: `12.75s` (`val_loss=0.121389`)
- Initial `128×2` LSTM run measured ~80s/epoch and was stopped to respect the laptop compute budget (completed `64×1`, `64×2`, and `128×1` LSTM trials remain logged in `reports/phase_4/experiment_log.csv`). Final budgeted comparison used `64×1` & `64×2`, `train_stride=6`, `val_stride=3`, `max_epochs=6`, and `3` seeds (`[42, 100, 2024]`).

## 5. Validation (3-Seed `mean ± std`) & One-Shot Test Results

- **Validation Gate:** Frozen configs saved to `reports/phase_4/frozen_configs.json` (`sha256: 7727e3003cfe8946cf56b0f66326ca5cb842fd829223529ef1cd9b0a9b044d3f`). One-shot test evaluation ran once after user `"approved"`.
- **Graph vs No-Graph Ablation:** `graph_temporal` clearly beats `gru` at every horizon on **both** validation (outside seed spread) and test, with **33% fewer parameters** (`26,572` vs `39,564`):
  - Test `15m`: `3.1631` vs `3.2224` (**-0.0593 MAE**)
  - Test `30m`: `3.7580` vs `3.8969` (**-0.1389 MAE**)
  - Test `60m`: `4.7307` vs `5.0406` (**-0.3099 MAE**)
- **Vs Phase 3 Reference (Test MAE):**
  - All 3 DL models beat **`persistence`** (`3.4643` / `4.1571` / `5.3138`) at every horizon.
  - Under this laptop compute budget (6 epochs, `train_stride=6`), **Phase 3 `xgboost`** (`3.0504` / `3.6276` / `4.2792`) outperforms all 3 lightweight DL models on test MAE. Longer training on full windows with richer temporal/lag conditioning or stronger spatio-temporal architectures would be needed to surpass tuned XGBoost.
- **Reproducibility note:** CPU runs are deterministic; MPS kernels may not be bit-identical across runs.

## 6. Checkpoints & Security

All checkpoints are saved as `state_dict` `.pt` files under `models/deep_learning/<model>/` (gitignored) with metadata JSON + SHA-256 verified before loading via `torch.load(..., weights_only=True)`.

## 7. Known Environment Limitation (macOS Dual `libomp`)

On macOS Apple Silicon, importing `xgboost` (linked against Homebrew `libomp.dylib`) and `torch` (which bundles its own `libomp.dylib`) inside the **same Python process** deadlocks inside `nn.LSTM` even with `KMP_DUPLICATE_LIB_OK=TRUE`. Because of this, run Phase 1–3 tests and Phase 4 PyTorch tests in separate `pytest` processes (both suites pass 100%: `53/53` and `14/14`, **67/67 total**).

