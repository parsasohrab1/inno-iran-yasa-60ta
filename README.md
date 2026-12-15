# Iran Yasa Rubber — Intelligent Defect Inspection System

2D/3D imaging + deep learning inspection of rubber products. Full requirements: [docs/SRS.md](docs/SRS.md) (Persian).

## Layout
| Path | Purpose (SRS ref) |
|---|---|
| `backend/` | FastAPI: JWT auth + RBAC, inspections, QC review, KPIs, trend/Pareto/SPC, CSV/XLSX export, image storage, WebSocket feed (FR-3, FR-4) |
| `ai/` | Synthetic data, YOLO conversion/training, U-Net, ONNX detector (FR-2); **public-data maturity level 5 eval** |
| `acquisition/` | Camera abstraction (simulated) and line loop client (FR-1) |
| `frontend/` | React + Vite dashboard, fa/en with RTL (NFR-8) |
| `deploy/` | docker-compose, Mosquitto, Prometheus (NFR-7, NFR-9) |
| `results/maturity5/` | Measured `results.json` + figures from the public-data pipeline |
| `scripts/download_public_data.py` | Downloads KolektorSDD2 + Magnetic Tile with checksums |

## Maturity level 5 evidence

Validated prototype on **real public industrial surface-defect images** (not synthetic substitution presented as real).

| Item | Detail |
|---|---|
| Primary dataset | [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) — CC BY-NC-SA 4.0; zip SHA-256 in `data/real/kolektorsdd2.sha256`; provenance `data/real/provenance.json` |
| External dataset | [Magnetic Tile Defect](https://github.com/abin24/Magnetic-tile-defect-datasets.) — zeroshot transfer + in-domain software check |
| Reproduce (one command) | `python -m ai.validation.public_surface_eval` (downloads if missing, then trains/evaluates/writes results) |
| Held-out protocol | Official KSDD2 train/test; 20% stratified calibration holdout from train for thresholds only |
| Baselines | IsolationForest (negatives-only), LogisticRegression, RandomForest vs proposed GradientBoosting |
| Headline (measured) | See `results/maturity5/results.json` → `headline_metrics` (ROC-AUC ≈ 0.918 on KSDD2 test; 95% bootstrap CI reported; ~64.5% defect capture at 10% inspection budget) |
| Figures | `results/maturity5/figures/fig1_ksdd2_roc.png` … `fig4_external_transfer_auc.png` |
| Differentiation | **Image-based** risk-ranked visual QC triage — not techinco-RBI tabular API-style RBI matrices, not corrosion-60ta remaining-life tables; PHMSA unused on purpose |
| Limits | Public sets ≠ Iran Yasa rubber compounds; zeroshot Magnetic Tile transfer near chance (honest); no plant deployment / closed-loop reject / API 581 certification claims |

```bash
pip install -r ai/requirements.txt
python -m ai.validation.public_surface_eval          # maturity level 5 pipeline
pytest ai/tests -q
```

## Run (product stack)
```bash
# backend  (default login admin/admin in dev — set ADMIN_PASSWORD and JWT_SECRET for anything real)
cd backend && python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt && uvicorn app.main:app --reload   # /docs for OpenAPI
pytest

# frontend
cd frontend && npm install && npm run dev      # http://localhost:5173

# simulated production line feeding the backend
python -m acquisition.run_line --line 1 --rate 30

# full stack
docker compose -f deploy/docker-compose.yml up --build
```

## Model pipeline (synthetic / optional YOLO path)
```bash
pip install -r ai/requirements.txt torch ultralytics onnxruntime
python -m ai.datagen.synthetic_data_generator --samples 2500 --augment 4 --out data/synthetic
python -m ai.training.convert_to_yolo --src data/synthetic --dst data/yolo
python -m ai.training.train_yolo --data data/yolo/data.yaml --epochs 50     # exports ONNX
python -m ai.training.unet --root data/synthetic                     # segmentation
python -m acquisition.run_line --source data/yolo/images/test --loop
python -m ai.validation.hil_replay --images data/yolo/images/test --labels data/yolo/labels/test \
    --model data/models/best.onnx --report data/models/hil_report.json
```

Shape check against a reference template (catches deformation, which box detectors miss):
```bash
python -m ai.inference.shape_check fit --images data/yolo_v2/images/train --labels data/yolo_v2/labels/train \
    --out data/models/ring_template.json
python -m ai.validation.hil_replay ... --template data/models/ring_template.json
```

Validation protocol (plant path): [docs/VALIDATION_PROTOCOL.md](docs/VALIDATION_PROTOCOL.md). Public-data maturity level 5 evidence is the section above and `results/maturity5/`.

## Roles
`operator` (view, post inspections) · `qc` (review, analytics, reports) · `manager` (analytics, reports) · `maintenance` (analytics) · `admin` (everything, user management).

## Honest product status
- Maturity level 5 **public-data** screening study is measured and reproducible (this README section).
- Factory YOLO on Iran Yasa parts, GigE/GenICam, PLC triggers, and 72 h shadow mode remain incomplete (see validation protocol).
- Few-shot learning, Grad-CAM, continuous-learning retrain job, Digital Twin, LDAP/AD, PDF reports, Alembic migrations, TLS: not done.
