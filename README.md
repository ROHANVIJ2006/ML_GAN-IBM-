# PrivSynth — Privacy-Preserving Synthetic Data Platform

> **Private data. Real insight.**
> Generate measurable, evidence-backed synthetic data with built-in privacy attack testing.

PrivSynth is a full-stack research platform for synthetic data evaluation. It supports:

- **Classification** (binary and multiclass)
- **Regression** (continuous numeric target)
- **Unsupervised generation** (no target required)

---

## 🏗️ Project Structure

```
PrivSynth/
├── api.py                  # FastAPI entry point
├── requirements.txt        # Python dependencies
├── vercel.json             # Vercel deployment config (frontend only)
├── backend/                # FastAPI backend
│   ├── api/                # API route handlers
│   ├── services/           # Business logic (experiments, datasets, PDF)
│   ├── models.py           # SQLAlchemy ORM models
│   ├── schemas.py          # Pydantic request/response schemas
│   └── db.py               # SQLite database setup
├── privsynth/              # Core ML library
│   ├── data.py             # Data loading, encoding, nested splitting
│   ├── evaluate.py         # Utility (classification/regression/unsupervised)
│   ├── generators.py       # CTGAN, TVAE, Tabular Diffusion generators
│   ├── attacks.py          # MIA, Rare-record, Shadow MIA
│   ├── adaptive.py         # Search strategies (adaptive, random, grid)
│   ├── controller.py       # Optuna-based controller
│   ├── dp.py               # DP-SGD + RDP accounting
│   └── validity.py         # Synthetic data validity checks
├── design/                 # React + TypeScript frontend (Vite)
│   ├── src/
│   │   ├── App.tsx         # Main UI (all 11 pages)
│   │   ├── api/            # API client, hooks, adapters
│   │   └── index.css       # Styles
│   └── package.json
├── tests/                  # pytest test suite (29 tests)
├── results/                # Experiment results (runs.csv, validation.json)
└── docs/                   # API contract & documentation
```

---

## 🚀 Quick Start (Local)

### Backend
```bash
cd PrivSynth
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend
```bash
cd design
npm install
npm run dev        # http://localhost:5173
```

---

## 🌐 Deploy to Vercel (Frontend)

The frontend is a **static React SPA** that runs in Vercel for free.

> ⚠️ The **backend (FastAPI + ML)** runs locally on your machine — it cannot run on Vercel (Python ML + heavy dependencies). The frontend connects to your local backend at `http://localhost:8000`.

### Vercel Setup Steps
1. Push this repo to `https://github.com/ROHANVIJ2006/ML_GAN-IBM-`
2. Import the repo in [vercel.com](https://vercel.com)
3. Set:
   - **Framework preset**: Other
   - **Build Command**: `cd design && npm install && npm run build`
   - **Output Directory**: `design/dist`
4. Deploy → Vercel hosts the UI at `https://your-app.vercel.app`

---

## 📊 Experiment Types

| Type | Target | Utility Metric |
|------|--------|----------------|
| Classification | Binary / multiclass label | TSTR/TRTR ROC-AUC ratio |
| Regression | Numeric column | RMSE ratio (synthetic vs real) |
| Unsupervised | None required | Statistical fidelity (KS, TVD) |

### Classification Requirements
- At least **2 classes**
- At least **10 rows per class**
- At least **50 total rows**

### Regression Requirements
- Numeric target column
- At least 2 distinct values

### Unsupervised
- No target needed — works on any tabular CSV

---

## 🔒 Privacy Evaluation Pipeline

```
Real CSV
   │
   ▼
 split_nested() — 6-way stratified partition
   │
   ├── tr (20%)    → Generator training
   ├── aux (40%)   → Attacker auxiliary data (encoder, shadow models)
   ├── ho_c (8%)   → Search: privacy holdout
   ├── te_c (12%)  → Search: utility test
   ├── ho_f (8%)   → Final: privacy holdout (sealed)
   └── te_f (12%)  → Final: utility test (sealed)
   │
   ▼
 Generator (CTGAN / TVAE / Diffusion)
   │
   ▼
 Privacy Attacks: Distance MIA, Density MIA, Classifier MIA, Rare-record MIA
   │
   ▼
 Utility Evaluation: TSTR vs TRTR (RF + LR)
   │
   ▼
 Acceptance limits → Winner → Final confirmation on sealed partitions
```

---

## 🧪 Tests

```bash
pytest tests/ -v
```
29 tests covering API, E2E flow, Phase 2 (PDF/MLflow/Auth), Phase 3 (DP-SGD), and experiment types.

---

## 📋 Requirements

- Python 3.11+
- Node.js 18+
- PyTorch (CPU is fine)
- See `requirements.txt` for all Python packages
