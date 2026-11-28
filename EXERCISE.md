# EXERCISE — Ball-Pen Defect Detection 


---

## Learning objectives

By the end of this exercise you should be able to:

1. Structure an ML project so training, inference, and serving are independently testable.
2. Track experiments with MLflow and promote a model from `Staging` → `Production` via the Model Registry.
3. Wrap an inference path in a containerized HTTP service.
4. Detect a data-distribution shift in production traffic using statistical tests.
5. Configure a CI pipeline that gates merges on tests and lint.

---

## Background — the production line

The pen comapny assembles ball pens in five stations: barrel injection, ink-tube insertion, tip mounting, cap mounting, branding. A 1024×1024 monochrome camera photographs each pen. We will simulate this camera with a synthetic generator (see `data/generate_synthetic_data.py`) so you do not need real factory imagery.

**Classes:**

| label | description | typical cause |
|---|---|---|
| `ok` | conforming unit | — |
| `missing_cap` | no cap on the pen | cap-station feeder jam |
| `ink_leak` | dark blot near tip | ink-tube over-pressure |
| `bent_body` | barrel curvature > 2° | injection molder cooling fault |
| `broken_tip` | tip absent or fractured | tip-station pick-and-place error |

**Business cost:** every defective pen escaping detection costs the plant ~€0.18 in returns and reputation. The line runs 16 hours/day.

---

## Tasks

Each task lists the file(s) you must edit. Look for `# TODO(student):` markers in the code. The skeleton already runs end-to-end on a tiny dummy path; your job is to replace the placeholders with real implementations.

### Task 1 — Data pipeline (1 h)
**Files:** `src/data/dataset.py`, `data/generate_synthetic_data.py`

- [ ] Run the synthetic generator with `--n-per-class 400` and inspect a few images.
- [ ] Implement `BallPenDataset.__getitem__` to load an image + its integer label.
- [ ] Implement `build_dataloaders(...)` to return train / val / test loaders with a stratified split (70/15/15).
- [ ] Add a unit test in `tests/test_data.py` that asserts the split sizes and class balance.

### Task 2 — Model and training (2 h)
**Files:** `src/models/classifier.py`, `src/training/train.py`

- [ ] Implement a small CNN (≤ 1 M params is fine) in `SimpleCNN`.
- [ ] In `train.py`, log to MLflow: hyperparameters, train/val loss per epoch, final test accuracy, confusion matrix as an artifact, and the model itself with `mlflow.pytorch.log_model`.
- [ ] Save the trained weights to `artifacts/model.pt` (already wired, just don't break it).
- [ ] **Promote** the best run to the registry stage `Staging` programmatically (see hints in the file).

### Task 3 — Inference service (1.5 h)
**Files:** `src/inference/predict.py`, `src/api/app.py`

- [ ] Complete `Predictor.predict(image_bytes)` so it returns `{"label": str, "confidence": float, "model_version": str}`.
- [ ] Wire `POST /predict` (multipart upload, single image) and `GET /health` in FastAPI.
- [ ] Make the model location configurable via env var `MODEL_URI` (e.g. `models:/ballpen-defect/Production`).
- [ ] Add a test in `tests/test_api.py` using `TestClient`.

### Task 4 — Containerization (45 min)
**Files:** `Dockerfile`, `docker-compose.yml`

- [ ] Finish the `Dockerfile` — multi-stage if you can, but a single stage is acceptable.
- [ ] Make `docker-compose up` start the API + an MLflow tracking server.
- [ ] Document the build & run commands in `REPORT.md`.

### Task 5 — CI (45 min)
**Files:** `.github/workflows/ci.yml`

- [ ] On every PR: install deps, run `ruff` and `pytest`, build the Docker image.
- [ ] Cache pip downloads.
- [ ] Fail the job if test coverage on `src/` drops below 60%.

### Task 6 — Drift detection (1 h)
**Files:** `src/monitoring/drift.py`

- [ ] During training, persist a **reference profile** of pixel-mean and pixel-std per channel to `artifacts/reference_profile.json`.
- [ ] Implement `detect_drift(live_batch, reference)` using a Kolmogorov–Smirnov test (`scipy.stats.ks_2samp`) and return a dict with per-channel `p_value` and a global `drift_detected` flag (threshold `α = 0.01`).
- [ ] Add a CLI: `python -m src.monitoring.drift --live data/live_sample/ --reference artifacts/reference_profile.json`.

### Task 7 — Report (30 min)
Write `REPORT.md` covering:
- A diagram of your pipeline (any tool — even ASCII).
- Final test accuracy + per-class F1.
- One thing that **surprised** you and one **failure mode** you would address next.
- How you would re-train automatically when drift is detected.

---

## Stretch goals (optional, +20% on rubric)

- **S1.** Replace the CNN with a fine-tuned `resnet18` from `torchvision` and compare.
- **S2.** Add a `make retrain` target that pulls new labelled data from `data/incoming/`, retrains, and only promotes the new model if test accuracy improves by ≥ 1 pp.
- **S3.** Instrument the API with Prometheus metrics (`request_latency_seconds`, `predictions_total{label=...}`).
- **S4.** Replace the synthetic dataset with real images of pens you photograph yourself (≥ 50 images, ≥ 2 defect types).

---

## Grading rubric (100 pts)

| Criterion | Pts |
|---|---|
| Task 1 — data pipeline & tests | 12 |
| Task 2 — training, MLflow tracking, registry | 22 |
| Task 3 — inference service | 18 |
| Task 4 — Docker & compose | 10 |
| Task 5 — CI green on main | 12 |
| Task 6 — drift detection | 14 |
| Task 7 — report quality | 8 |
| Code quality, structure, docstrings | 4 |
| **Total** | **100** |

Stretch goals can add up to **+20 pts** but cannot exceed 100 in total.

---

## Submission checklist

- [ ] Repository is public or shared with the instructor.
- [ ] `main` branch is green on CI.
- [ ] `docker compose up` works on a fresh clone.
- [ ] `REPORT.md` is committed at the repo root.
- [ ] At least 6 commits, with descriptive messages (we look at your history).

Good luck — and remember: **a model that isn't in production is just a notebook.**
