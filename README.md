# Ball-Pen Defect Detection — Vision



## Scenario

Imagine a ball-pen production line that assembles 12,000 pens/hour. A camera mounted above the conveyor belt photographs every pen. Currently, two human inspectors review a sample of these images and reject defective units. Their throughput is the bottleneck of the line and roughly 4% of defective pens still reach customers.

The goal is to **automate defect detection** with computer vision and put the model into a real production setting.

## What you will build

A small but realistic ML system covering:

1. **Data**: synthetic image generator that simulates the conveyor camera (5 classes: `ok`, `missing_cap`, `ink_leak`, `bent_body`, `broken_tip`).
2. **Training**: a CNN classifier with experiment tracking (MLflow) and config-driven runs (Hydra-style YAML).
3. **Serving**: a FastAPI inference service that loads the registered model and exposes a `/predict` endpoint.
4. **Quality gates**: unit tests, a data validation step, and a Dockerfile.
5. **CI**: a GitHub Actions workflow that lints, tests, and builds the image on every PR.
6. **Monitoring**: a drift detection script comparing live image statistics against a training reference.

## Repo layout

```
ballpen-defect-mlops/
├── EXERCISE.md              # <-- start here, contains all student tasks
├── README.md                # this file
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .github/workflows/ci.yml
├── configs/default.yaml
├── data/
│   └── generate_synthetic_data.py
├── src/
│   ├── data/dataset.py
│   ├── models/classifier.py
│   ├── training/train.py
│   ├── inference/predict.py
│   ├── api/app.py
│   └── monitoring/drift.py
├── pipelines/train_pipeline.py
└── tests/
    ├── test_data.py
    ├── test_model.py
    └── test_api.py
```

## Quick start

### Note on NumPy Compatibility

The `requirements.txt` specifies `numpy<2` to ensure compatibility with PyTorch, torchvision, and scipy. Modules compiled with NumPy 1.x cannot run in NumPy 2.x. This constraint is already configured.

### Setup and Run (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Expected: shell prompt changes to (.venv) prefix
```

```powershell
# 2. Install dependencies (numpy<2 is enforced)
pip install -r requirements.txt

# Expected: All packages installed successfully including:
# - torch==2.2.2
# - torchvision==0.17.2
# - numpy<2 (e.g., numpy-1.26.4)
```

```powershell
# 3. Generate synthetic dataset
python data/generate_synthetic_data.py --out data/raw --n-per-class 400

# Expected: Creates data/raw/{ok,missing_cap,ink_leak,bent_body,broken_tip}/ 
# directories with 400 synthetic PNG images each (2000 total)
```

```powershell
# 4. Start MLflow tracking server
# IMPORTANT: `mlflow ui` blocks the terminal and keeps running until you stop it
# (Ctrl+C), so run it in a NEW/separate PowerShell window — not the one you'll
# use for step 5 onward. In that new window, activate the venv first since
# activation is per-window and mlflow.exe lives in .venv\Scripts:
cd "path\to\BallPenDefectDetection"
.venv\Scripts\Activate.ps1
mlflow ui --backend-store-uri ./mlruns

# Expected: MLflow UI available at http://localhost:5000
# Leave this window open and running, then continue with the next steps
# in your original terminal.
```

> **Troubleshooting: `mlflow : command not found`**
> This means the folder containing `mlflow.exe` isn't on your `PATH`. Make sure the venv is
> activated in that terminal (`.venv\Scripts\Activate.ps1`) — activation adds `.venv\Scripts`
> to `PATH` for the session, which is where `pip install` puts `mlflow.exe`.
>
> If it still isn't found (e.g. you installed without a venv), either run it via Python directly:
> ```powershell
> python -m mlflow ui --backend-store-uri ./mlruns
> ```
> or add pip's script directory to `PATH` permanently:
> ```powershell
> # Find the directory
> python -m site --user-base
> # Append \Python3xx\Scripts to that path, then add it to PATH for your user account:
> [Environment]::SetEnvironmentVariable("Path", $env:Path + ";<paste-the-Scripts-path-here>", "User")
> # Restart the terminal afterwards for the change to take effect
> ```

```powershell
# 5. Train the model
python -m src.training.train --config configs/default.yaml

# Expected output:
# Using device: cpu
# epoch 01  train_loss=1.5363  val_loss=1.5415  val_acc=0.3967
# epoch 02  train_loss=1.3767  val_loss=1.2711  val_acc=0.5200
# ...
```

```powershell
# 6. Start the FastAPI server (in a new terminal)
.venv\Scripts\uvicorn src.api.app:app --reload --port 8000

# Expected:
# INFO:     Uvicorn running on http://127.0.0.1:8000
# INFO:     Application startup complete
```

```powershell
# 7. Test the prediction endpoint (in a new terminal)
curl.exe -X POST -F "file=@data/raw/ok/000.png" http://localhost:8000/predict

# Expected response:
# {"prediction":"ok","confidence":0.95}
```

## Makefile shortcuts

Instead of typing out the commands above, `Makefile` wraps the common
tasks: `install`, `data`, `train`, `test`, `lint`, `serve`, `docker`, `clean`.

```bash
make install   # python -m pip install -r requirements.txt
make data      # generate the synthetic dataset
make train     # train the model
make test      # run the test suite
make lint      # run ruff
make serve     # start the FastAPI server (reload, port 8000)
make docker    # docker build -t ballpen-defect-api .
make clean     # remove artifacts, mlruns, and generated data
```

### Installing `make` on Windows

Windows doesn't ship with `make`, and it's **not** included by Git for
Windows' Git Bash either. Install it with [winget](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install --id GnuWin32.Make -e
```

This installs `make.exe` under `C:\Program Files (x86)\GnuWin32\bin`. Add
that folder to your user `PATH` if the installer didn't do it for you.

**Important:** updating `PATH` only affects *new* processes — reloading the
VS Code window or just opening a new integrated terminal tab is **not**
enough, because VS Code's terminal still inherits the PATH the main VS Code
process started with. You must **fully quit VS Code (close all windows, or
File > Exit) and relaunch it** for `make` to be picked up in its terminal.

Confirm it worked in a fresh terminal:

```powershell
make --version
```

Alternatively, if you have WSL installed, `sudo apt install make` inside
your WSL distro works too — just run `make <target>` from the repo folder
mounted under `/mnt/c/...`.

## CMMS production-line integration (live HMI inspection)

Goal: every time the simulated line in `CMMS1\hmi.py` assembles (or rejects)
a pen, a random "camera frame" is shown on the HMI, classified by the model
trained in this repo, and the result (image, verdict, confidence) is
persisted to a database — the same way a real vision station would report
back to the line controller.

This assumes `CMMS1` is checked out as a sibling folder (`Advanced Programming
Projects Gr1\CMMS1`, same as this repo) and that you've already completed
Quick start steps 1–6 here (trained model at `artifacts/model.pt`, FastAPI
serving on `http://localhost:8000`).

1. **Keep the two projects decoupled — call the model over HTTP.**
   `hmi.py` has no `torch` dependency today; don't add one. Instead it talks
   to the FastAPI service from this repo (Step 6) over `http://localhost:8000/predict`,
   the same endpoint we tested with `curl` in Step 7.
   *Expected outcome:* FastAPI (this repo) and the HMI (CMMS1) can run as two
   independent processes, started separately.

2. **Install two extra packages in the CMMS1 environment:**
   ```powershell
   pip install pillow requests
   ```
   *Why:* Pillow renders a PNG inside Tkinter (`ImageTk.PhotoImage`); `requests`
   calls the `/predict` endpoint. Everything else `hmi.py` uses is stdlib.

3. **Add a "camera" sampler**, `CMMS1\vision_camera.py`, that picks a random
   PNG from this repo's generated dataset instead of a real frame grabber:
   ```python
   import os, random
   from pathlib import Path

   DATA_DIR = Path(os.environ.get(
       "BALLPEN_DATA_DIR",
       Path(__file__).parent.parent / "BallPenDefectDetection" / "data" / "raw",
   ))

   def grab_frame() -> Path:
       classes = [d for d in DATA_DIR.iterdir() if d.is_dir()]
       cls = random.choice(classes)
       return random.choice(list(cls.glob("*.png")))
   ```
   *Expected outcome:* `grab_frame()` returns a path like
   `...\data\raw\ink_leak\0123.png`, picked uniformly across the 5 classes —
   simulating an unknown incoming part.

4. **Add a vision client**, `CMMS1\vision_client.py`, wrapping the HTTP call:
   ```python
   import os, requests

   API_URL = os.environ.get("BALLPEN_API_URL", "http://localhost:8000")

   def classify(image_path) -> dict:
       with open(image_path, "rb") as f:
           r = requests.post(f"{API_URL}/predict",
                              files={"file": (image_path.name, f, "image/png")},
                              timeout=5)
       r.raise_for_status()
       return r.json()  # {"label": ..., "confidence": ..., "model_version": ...}
   ```
   *Expected outcome:* `classify(path)` returns the same JSON shape verified
   in Quick start Step 7.

5. **Add a `vision_inspections` table** in a new SQLite file `CMMS1\vision.db`
   (kept separate from the existing `cmms.db` maintenance schema), following
   the same `sqlite3` pattern as `CMMS\cmms_database.py`:
   ```sql
   CREATE TABLE IF NOT EXISTS vision_inspections (
       id              INTEGER PRIMARY KEY AUTOINCREMENT,
       pen_serial      INTEGER NOT NULL,
       image_path      TEXT NOT NULL,
       predicted_label TEXT NOT NULL,
       confidence      REAL NOT NULL,
       model_version   TEXT,
       is_defective    INTEGER NOT NULL,
       created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
   );
   ```
   *Expected outcome:* a `VisionDB` helper class with an `insert(...)` method,
   mirroring `CMmsDatabase`.

6. **Emit a new event from the production line.** In `hmi.py`'s
   `InstrumentedLine._assemble_one`, right after the `final_qc` stage (for
   both the assembled and rejected outcomes), call `grab_frame()` +
   `classify(...)` and push a new event type onto `self._q`:
   ```python
   EVT_VISION = "vision"
   ...
   frame = grab_frame()
   result = classify(frame)
   self._q.put({
       "type": EVT_VISION,
       "pen_serial": pen.serial,
       "image_path": str(frame),
       "label": result["label"],
       "confidence": result["confidence"],
       "model_version": result["model_version"],
       "is_defective": result["label"] != "ok",
   })
   ```
   *Expected outcome:* one `EVT_VISION` event per pen reaching final QC,
   independent of the line's own simulated QC roll — the vision model judges
   every pen on its own.

7. **Add a "VISION INSPECTION" panel** to `HMI._build_ui`, next to
   `_build_thermal_panel`: a `tk.Label(image=...)` for the frame plus
   `StringVar`s for predicted label and confidence.

8. **Handle `EVT_VISION` in `HMI._poll`**: load the image with
   `ImageTk.PhotoImage(Image.open(image_path).resize((128, 128)))` (keep a
   reference on `self`, e.g. `self._vision_img`, so Tkinter doesn't garbage
   collect it), update the label/confidence text (green for `ok`, red
   otherwise), and call `VisionDB.insert(...)` to persist the row.
   *Expected outcome:* the panel updates live as the line runs, and each
   update adds one row to `vision_inspections`.

9. **Run it end-to-end:**
   ```powershell
   # Terminal 1 (this repo) — tracking + serving, as in Quick start Steps 4 & 6
   mlflow ui --backend-store-uri ./mlruns
   # Terminal 2 (this repo)
   .venv\Scripts\uvicorn src.api.app:app --reload --port 8000
   # Terminal 3 (CMMS1)
   python hmi.py
   ```
   Press **START** and confirm the vision panel updates every cycle, then
   check the database:
   ```powershell
   sqlite3 vision.db "select * from vision_inspections order by id desc limit 5;"
   ```
   *Expected outcome:* rows accumulate with plausible labels/confidences
   matching what's shown on the panel.

10. **Known gotchas that carry over from this repo:** the FastAPI endpoint
    needs zero-padded filenames (`0000.png`, not `000.png`) — irrelevant here
    since `grab_frame()` globs real filenames — and `mlflow ui`/training both
    need `MLFLOW_ALLOW_FILE_STORE=true` set in whichever terminal runs them
    (see Step 4/5 troubleshooting above); the HMI integration doesn't talk to
    MLflow directly, so it's unaffected.

## Deliverables

Read `EXERCISE.md` for the full list of tasks, deliverable checkpoints, and the grading rubric.
