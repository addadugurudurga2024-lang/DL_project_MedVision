# Model Methodology — DenseNet-121 Multi-Label Research Baseline

**Configuration Reference:** [configs/model_config.yaml](../configs/model_config.yaml), [configs/training_config.yaml](../configs/training_config.yaml)  
**Model Definition:** [ml/models/densenet121_model.py](../ml/models/densenet121_model.py)  
**Runtime Loader:** [backend/app/models/model_manager.py](../backend/app/models/model_manager.py)

---

## 1. Architecture & Initialization

- **Backbone:** `torchvision.models.densenet121(weights=None)` (trained from scratch with random Kaiming initialization; seed `42`).
- **Parameter Count:** `6,957,956` parameters (`Linear(1024, 4)` classifier, `dropout_rate=0.0`).
- **Target Classes (Fixed Order):**
  1. `Cardiomegaly` (`index 0`)
  2. `Effusion` (`index 1`)
  3. `Pneumonia` (`index 2`)
  4. `Pneumothorax` (`index 3`)

---

## 2. Canonical Preprocessing Specification (`phase2_train_norm_rgb_224_v1`)

1. Convert validated decoded image cleanly to 3-channel `"RGB"`.
2. Direct bilinear resize (`InterpolationMode.BILINEAR`) to `224 x 224` pixels.
3. Scale pixel intensities from `[0, 255]` to `[0.0, 1.0]` via `ToTensor()`.
4. Normalize with training-split statistics:
   - `mean = [0.50591, 0.50591, 0.50591]`
   - `std  = [0.25116, 0.25116, 0.25116]`

Phase 10 comparative testing confirmed that altering inference geometry dynamically (such as zero-black letterbox padding on non-square inputs) induces extreme logit distortions (`Pneumonia` score collapsed `0.3524 -> 0.0072` on a `2828x2320` test case), so direct `224 x 224` resizing is strictly preserved for `baseline_epoch1`.

---

## 3. Output Formulation & Interpretation

The model returns 4 raw unnormalized logits `z = DenseNet121(x)` without an internal Softmax/Sigmoid layer (`BCEWithLogitsLoss` stability during training). At inference, element-wise `sigmoid(z_i)` transforms each logit into `[0.0, 1.0]`.

**Scientific Constraint:** Because multi-label sigmoids are evaluated independently and were not recalibrated onto target clinical cohorts, raw output values indicate relative network response scores only — not calibrated diagnostic probabilities.

---

## 4. CPU Lifecycle & Concurrency Controls

- **Singleton Model Load:** `DenseNetModelManager.load_model()` executes once during FastAPI lifespan startup, verifies SHA-256 (`4f7fa8bbba4e9fc9c5928ef89992095c4d6311404f9af365f7a2f63b4e47062f`), freezes gradients (`requires_grad=False`), sets `model.eval()`, and bounds intra-op CPU threads (`pytorch_cpu_threads=4`).
- **Inference Semaphore:** `InferenceService.acquire_inference_slot()` limits active CPU forward passes (`max_concurrent_inference=1`, queue ceiling `max_inference_queue_waiters=4`, wait timeout `15.0s`), raising HTTP `503 SERVICE_BUSY` immediately when saturated.

---

## 5. Checkpoint Availability Notice

Binary `.pth` files (`84.4 MB` for `baseline_epoch1/best_model.pth`) are excluded from version control via `.gitignore` to respect repository weight limits and upstream NIH dataset guidelines. Place the verified local checkpoint at:

```text
artifacts/models/densenet121/baseline_epoch1/best_model.pth
```

Or set `MODEL_CHECKPOINT_REL_PATH` and `EXPECTED_CHECKPOINT_SHA256` in `.env`. Without this file, the API runs in degraded readiness (`GET /health` -> `200`, `GET /health/ready` -> `503`).
