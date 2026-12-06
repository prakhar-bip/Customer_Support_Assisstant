# Core ML Customer Support Assistant (`@AmazonHelp`)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero LLMs](https://img.shields.io/badge/Architecture-100%25%20Core%20ML%20(Zero%20LLMs)-0ea5e9.svg)]()
[![Deployable](https://img.shields.io/badge/Deploy-Render%20%7C%20Vercel-10b981.svg)]()
[![Tests](https://img.shields.io/badge/Tests-28%2F28%20Passing-brightgreen.svg)]()

An end-to-end, production-ready **Core Machine Learning** customer support triage, precedent retrieval, escalation routing, and grounded response synthesis system for `@AmazonHelp` — **built strictly with `scikit-learn`, `scipy`, and `numpy` (zero LLM APIs, zero PyTorch, zero external inference keys)** and packaged with a FastAPI backend + interactive web UI ready for **Render** and **Vercel** deployment.

---

## Architecture (100% Core ML)

```
                      Incoming Customer Inquiry
                                 │
                                 ▼
                    [Stage 1: Preprocessing]
              (NFKC normalization, control char cleanup,
               whitespace collapse, handle & PII scrubbing)
                                 │
                                 ▼
               [Stage 2: Core ML Intent Classifier]
             (TF-IDF 1-2 grams, 15k features + Balanced
              Multinomial Logistic Regression across 10 intents)
                                 │
                                 ▼
          [Stage 3: Core ML Historical Precedent Retrieval]
          (Hybrid Word+Char TF-IDF + 128-dim TruncatedSVD LSA
           cosine search over 12,000 verified resolutions)
                                 │
                                 ▼
           [Stage 4: Core ML Escalation & Safety Routing]
          (Supervised TF-IDF Escalation Risk Classifier +
           calibrated multi-signal gates + 7 safety regex rules)
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       Decision: `AUTO_HANDLE`         Decision: `ESCALATE`
                 │                               │
                 ▼                               ▼
     [Stage 5A: Grounded Synthesis]    [Stage 5B: Safe Handoff]
    (ML precedent re-ranker +         (Deterministic privacy-safe
     entity/handle sanitizer +         specialist escalation reply)
     verified intent policy)
                 │                               │
                 └───────────────┬───────────────┘
                                 │
                                 ▼
                  FastAPI JSON + Web Dashboard
     {"intent", "intent_confidence", "retrieved_cases", "reply",
      "decision", "escalation_probability", "reason", "latency_ms"}
```

---

## Core ML Benchmarks (Golden Evaluation Set, $N = 200$)

All benchmarks are evaluated blindly on the quarantined 200-sample Golden Evaluation Set (`data/processed/golden_evaluation_set.jsonl`, 0 overlap with the 12,000-record training/retrieval knowledge base):

| Pipeline Stage | Metric | Measured Score |
| :--- | :--- | :---: |
| **Majority Baseline** | Accuracy / Macro F1 | 14.00% / 2.46% |
| **Intent Classification** (`TF-IDF + LogReg`) | Accuracy / Macro F1 / Weighted F1 | **90.50% / 91.27% / 90.30%** |
| **Core ML Retrieval** (`Hybrid TF-IDF + LSA-128`) | Hit@1 / Hit@3 / Hit@5 / MRR | **70.00% / 86.00% / 91.50% / 0.7844** |
| **Escalation Routing** (`ML Risk + Policy Gates`) | Accuracy / Auto-Handle Prec / Esc Recall | **66.50% / 81.73% / 71.64%** |
| **Response Synthesis** (`ML Re-Ranker + Policy`) | Evidence Citation / Conciseness / Zero-PII | **100.0% / 100.0% / 100.0%** |
| **End-to-End Inference** | Average Latency (CPU) | **27.44 ms** |

### Serialized Artifact Footprint
- `models/intent_tfidf_logistic_regression.joblib`: **1.19 MB**
- `models/retrieval_core_ml.joblib`: **21.61 MB**
- `models/escalation_classifier.joblib`: **0.17 MB**
- `data/processed/historical_knowledge_base.jsonl`: **13.03 MB**

---

## Repository Structure

```
.
├── api/
│   └── index.py                  # FastAPI web app & Vercel/Render ASGI entrypoint
├── static/
│   └── index.html                # Interactive Core ML Support Dashboard UI
├── src/
│   ├── preprocessing.py          # Text normalization, URL extraction, handle/PII sanitization
│   ├── train_classical_baseline.py # Intent classifier trainer (TF-IDF + LogisticRegression)
│   ├── predict_intent.py         # Intent inference engine
│   ├── build_knowledge_base.py   # Hybrid Word+Char TF-IDF + TruncatedSVD LSA index builder
│   ├── retrieve_resolutions.py   # Core ML cosine similarity retriever (12k cases)
│   ├── train_escalation_model.py # Supervised ML escalation risk classifier trainer
│   ├── tune_escalation_thresholds.py # Quarantined validation grid threshold calibrator
│   ├── escalation_policy.py      # Multi-signal ML + deterministic safety routing policy
│   ├── generate_response.py      # Core ML precedent re-ranker & policy response synthesizer
│   ├── pipeline.py               # End-to-end CoreMLSupportAgent orchestrator + CLI
│   ├── train_pipeline.py         # Unified 4-stage Core ML training & calibration runner
│   ├── evaluate_harness.py       # Comprehensive Golden Set evaluation harness
│   ├── evaluate_retrieval.py     # Retrieval Hit@k / MRR benchmark
│   ├── evaluate_generation.py    # Deterministic response synthesis quality benchmark
│   ├── evaluate_escalation.py    # Escalation routing safety & precision benchmark
│   ├── evaluate_pipeline.py      # 20-case end-to-end verification suite
│   └── generate_evaluation_plots.py # Publication-ready benchmark chart generator
├── tests/                        # Unit & FastAPI integration tests (28 tests)
├── models/                       # Lightweight serialized scikit-learn artifacts (~23 MB total)
├── data/
│   ├── processed/                # Quarantined 12k knowledge base & 200-case golden set
│   └── analysis/                 # JSON/CSV benchmark & calibration outputs
├── requirements.txt              # Lean production dependencies (Render & Vercel)
├── requirements-dev.txt          # Training, plotting, and pytest dependencies
├── render.yaml                   # Render blueprint configuration
├── Procfile                      # Render / WSGI-ASGI process definition
├── vercel.json                   # Vercel FastAPI routing & bundle exclusions
└── .vercelignore                 # Excludes tests/reports/raw data from serverless bundle
```

---

## Local Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Production runtime only (API + UI + Core ML inference):
pip install -r requirements.txt

# Or full dev/training/evaluation environment:
pip install -r requirements-dev.txt
```

### 2. Run the Web Dashboard & FastAPI Server
```bash
uvicorn api.index:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://localhost:8000` for the interactive dashboard, or `http://localhost:8000/docs` for Swagger OpenAPI docs.

### 3. Run via CLI or Python API
```bash
python src/pipeline.py --message "Where is my parcel? Tracking says out for delivery." --json
```
```python
from src.pipeline import run_support_agent

result = run_support_agent("My seller account was hacked and unauthorized orders were placed!")
print(result["decision"])  # ESCALATE
print(result["intent"])    # ACCOUNT_ACCESS_AND_SECURITY
print(result["reply"])     # Privacy-safe specialist escalation message
```

### 4. Retrain All Core ML Models & Re-run Benchmarks
```bash
# Re-train Intent Classifier, TF-IDF+LSA Retrieval Index, Escalation Model & Calibrate Thresholds
python src/train_pipeline.py

# Run Comprehensive Evaluation Harness & Plots
python src/evaluate_harness.py
python src/generate_evaluation_plots.py

# Run Unit & FastAPI Integration Tests
pytest tests/ -v
```

---

## Deployment Guide (Render & Vercel)

No API keys (`GEMINI_API_KEY` / `OPENAI_API_KEY`) are required. Only optional runtime settings from [`.env.example`](.env.example) (`APP_ENV`, `LOG_LEVEL`, `CORS_ORIGINS`, `PORT`) are used.

### Option A: Deploy on Render
1. Push this repository to GitHub.
2. On [Render](https://render.com), choose **New → Blueprint** (or **New → Web Service**) and connect the repository.
3. Render automatically reads [`render.yaml`](render.yaml):
   - **Build Command:** `pip install --no-cache-dir -r requirements.txt`
   - **Start Command:** `uvicorn api.index:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`

### Option B: Deploy on Vercel
1. Ensure [`vercel.json`](vercel.json), [`.vercelignore`](.vercelignore), [`requirements.txt`](requirements.txt), and [`api/index.py`](api/index.py) are committed.
2. Import the repository on [Vercel](https://vercel.com) (Framework Preset: **Other** / **FastAPI**).
3. Deploy — Vercel bundles `api/index.py`, `src/`, `static/`, `models/`, and `data/` with lightweight `scikit-learn` + `fastapi` dependencies (well within Vercel's serverless bundle limit).

---

## License

This project is licensed under the MIT License - see [`LICENSE`](LICENSE) for details.
