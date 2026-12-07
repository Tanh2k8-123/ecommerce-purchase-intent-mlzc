# E-Commerce Real-Time Purchase Intent Prediction API

> **Machine Learning Zoomcamp 2026 — Capstone Project 2**
> End-to-end tabular ML system that predicts real-time e-commerce session conversion (`revenue = 1`) from clickstream behavior, compares 5 tuned model families (`LogisticRegression`, `DecisionTree`, `RandomForest`, `XGBoost`, `LightGBM`), optimizes the business decision threshold, and deploys a lean `FastAPI` service packaged with `uv`, `Docker`, free Cloud hosting (Render / Hugging Face Spaces), and **Kubernetes (`k8s/`)**.

---

## 1. Problem Description

Online retail platforms lose revenue in two opposing ways: letting hesitant shoppers abandon their carts without help, and wasting promotional discounts on visitors who either would never buy or were already guaranteed to buy without a coupon.

This project solves a **real-time imbalanced binary classification problem**:
* **Input:** 17 clickstream session features (page counts & dwell times across administrative/informational/product pages, bounce/exit rates, Google Analytics `page_values`, month, visitor segment, traffic source, weekend/holiday proximity).
* **Output:**
  * Calibrated conversion probability (`purchase_probability`)
  * Binary purchase prediction (`will_purchase`) using a validation-tuned threshold (`0.45` instead of naive `0.50`)
  * Actionable 3-tier **`marketing_action`**:
    * `high_intent_no_discount` (`p >= 0.75`): likely to convert naturally — protect profit margin
    * `target_with_incentive` (`0.45 <= p < 0.75`): persuadable browser — trigger live chat or small incentive
    * `no_action` (`p < 0.45`): low intent — save marketing budget

### Why ROC-AUC, PR-AUC & Tuned Threshold F1?
Only **15.63%** of sessions result in a purchase (**5.4 : 1** class imbalance). Raw accuracy is misleading (predicting `0` for everyone still gets 84.4% accuracy with 0% buyer recall). Therefore we evaluate:
1. **Primary ranking metrics:** **ROC-AUC** and **PR-AUC (Average Precision)**
2. **Operational metric:** **F1-score, Precision, and Recall** at a validation-tuned threshold.

### System Architecture

```text
UCI Online Shoppers Archive (ID 468, Official ZIP)
        │
        ▼
data/download_data.py ──► Deduplicated CSV (12,205 clean sessions, 125 dups removed)
        │
        ▼
features.py (Shared Feature Engineering — zero training-serving skew)
  • 9 engineered clickstream ratios/logs + nominal string casting for ID codes
        │
        ▼
Stratified 60/20/20 Split (random_state=42)
        ├──► notebook.ipynb: EDA, Risk Ratios, Mutual Info, 5-Family Tuning & CV
        └──► train.py: Tuned LightGBM + Optimal Threshold (0.45) ──► 0.51 MB artifact
                                │
                                ▼
                   predict.py (FastAPI + Pydantic v2)
             [POST /predict, POST /predict/batch, GET /health]
                                │
                                ▼
              Dockerfile (uv, Python 3.12, non-root, no dev deps)
                      ├──► Render / Hugging Face Spaces (Free Cloud)
                      └──► Kubernetes k8s/ (Deployment, Service, HPA)
```

---

## 2. Dataset & EDA Summary

* **Source:** **UCI Online Shoppers Purchasing Intention Dataset** (ID `468`, Sakar et al., 2019 — [UCI Repository](https://archive.ics.uci.edu/dataset/468)).
* **Reproducibility:** Both `data/download_data.py` (fetches official UCI ZIP directly without credentials) and `data/online_shoppers_clean.csv` (~1.0 MB) are committed in the repo.

### Key EDA Findings (from [`notebook.ipynb`](notebook.ipynb))
* **Data audit & anti-leakage:** Raw dataset has **12,330 sessions** and **0 missing values**, but contains **125 exact duplicate rows**. Removing exact duplicates *before* Stratified 60/20/20 splitting leaves **12,205 unique sessions** (`train=7,323`, `val=2,441`, `test=2,441`, exact 15.63% conversion rate across splits).
* **Dominant behavioral signal:** Sessions with `page_values > 0` convert at over 50%, vs. ~4% when `page_values == 0`. `exit_rates` (-0.21) and `bounce_rates` (-0.15) negatively correlate with purchases.
* **Strong seasonality (Risk Ratios vs. 15.63% global baseline):**
  * **November (`Nov`)**: 25.49% conversion (**1.63×** global average — Black Friday / Q4 surge)
  * **October (`Oct`)**: 20.95% (**1.34×**) | **September (`Sep`)**: 19.20% (**1.23×**)
  * **February (`Feb`)**: 1.66% (**0.11×**) | **March (`Mar`)**: 10.32% (**0.66×**)
* **Visitor type insight:** `New_Visitor` converts at **24.93% (1.59×)** vs. `Returning_Visitor` at **14.09% (0.90×)**.
* **Nominal ID handling:** `operating_systems`, `browser`, `region`, and `traffic_type` are nominal category codes (not ordinal numbers) and are explicitly cast to string categories before One-Hot Encoding inside `features.py`.

---

## 3. Modeling, Hyperparameter Tuning & Results

All 5 model families share the identical Stratified 60/20/20 split (`random_state=42`) and shared clickstream feature set (`features.py`).

### Validation Comparison Across 5 Model Families (2,441 Sessions)

| Model Family | Best Tuned Configuration | Val ROC-AUC | Val PR-AUC | Val F1 (@ 0.50) |
| :--- | :--- | :---: | :---: | :---: |
| **LightGBM** *(Champion)* | `num_leaves=15`, `lr=0.03`, `min_child_samples=20/40`, `n=300` | **0.9188** | **0.7262** | 0.6448 |
| **XGBoost** | `max_depth=5`, `lr=0.03`, `min_child_weight=3`, `n=300` | **0.9188** | 0.7261 | **0.6552** |
| **RandomForest** | `max_depth=12`, `min_samples_leaf=15`, `n=250` | 0.9167 | 0.7250 | 0.6373 |
| **DecisionTree** | `max_depth=6`, `min_samples_leaf=50` | 0.9073 | 0.6913 | 0.6167 |
| **LogisticRegression** *(Baseline)* | `StandardScaler + OHE`, `C=0.5`, `class_weight="balanced"` | 0.9045 | 0.6436 | 0.6228 |

* **5-Fold Stratified CV (`full_train`, 9,764 sessions):**
  * **LightGBM (`leaves=15, lr=0.03, mcs=40`):** **ROC-AUC = `0.9324 ± 0.0059`**, **PR-AUC = `0.7539 ± 0.0214`** *(selected champion — highest ROC-AUC & PR-AUC, 0.51 MB artifact!)*
  * XGBoost (`depth=3, lr=0.05, mcw=10`): ROC-AUC = `0.9313 ± 0.0053`, PR-AUC = `0.7474 ± 0.0209`
  * RandomForest (`depth=12, leaf=5`): ROC-AUC = `0.9295 ± 0.0038`, PR-AUC = `0.7526 ± 0.0202`
  * LogisticRegression (`C=0.5, balanced`): ROC-AUC = `0.9189 ± 0.0075`, PR-AUC = `0.6650 ± 0.0264`

### Held-Out Test Set Evaluation (2,441 Unseen Sessions, Evaluated Once)
* **Decision threshold tuned on Validation:** **`0.45`** (improved Val F1 from `0.6458 @ 0.50` to `0.6612 @ 0.45`)
* **Test ROC-AUC:** **`0.9364`** | **Test PR-AUC:** **`0.7515`**
* **Test F1 (`@ 0.45`):** **`0.6712`** (Precision = **`0.6917`**, Recall = **`0.6518`**, Accuracy = **`0.9000`**)
* **Test Confusion Matrix (`@ 0.45`):** `TN = 1,948`, `FP = 111`, `FN = 133`, `TP = 249`
* **Artifact:** `models/purchase_intent_model.bin` (**0.512 MB**) | **CPU latency:** **10.99 ms/session**

### Top 5 Most Important Features (LightGBM Split Importance)
5 of the top 10 features come directly from our shared clickstream engineering (`features.py`):
1. `exit_rates` (351) · 2. `page_values` (316) · 3. **`product_page_share`** (314) · 4. **`exit_minus_bounce`** (292) · 5. `administrative_duration` (276)

---

## 4. Project Structure

```text
ecommerce-purchase-intent-mlzc/
├── README.md
├── pyproject.toml                   # uv dependency spec (lean prod deps, xgboost in dev only)
├── uv.lock                          # Locked reproducible environment
├── .python-version                  # Python 3.12
├── Dockerfile                       # Lean production container (non-root, libgomp1, no dev deps)
├── .dockerignore
├── data/
│   ├── download_data.py             # Downloads official UCI ID 468 ZIP & deduplicates
│   ├── dataset_summary.json         # Checksum, duplicate audit & target breakdown
│   └── online_shoppers_clean.csv    # Clean dataset (12,205 rows, ~1.0 MB)
├── features.py                      # Shared clickstream feature engineering (zero train-serve skew)
├── notebook.ipynb                   # Complete EDA, Risk Ratios, 5-family tuning, CV & Test curves
├── train.py                         # Reproducible LightGBM training + threshold tuning script
├── predict.py                       # FastAPI web service (/predict, /predict/batch, /health)
├── test.py                          # Live HTTP smoke test for local, Docker, Cloud, or K8s
├── tests/
│   └── test_api.py                  # Automated FastAPI pytest suite
├── models/
│   ├── purchase_intent_model.bin    # Trained LightGBM + ColumnTransformer pipeline (0.51 MB)
│   └── model_metadata.json          # CV/Val/Test metrics, threshold curve & feature importances
├── k8s/
│   ├── deployment.yaml              # 2-replica Deployment with /health readiness & liveness probes
│   ├── service.yaml                 # LoadBalancer Service exposing port 80 -> 7860
│   └── hpa.yaml                     # HorizontalPodAutoscaler (2..6 replicas @ 70% CPU)
└── docs/
    └── deploy.md                    # Step-by-step Render, Hugging Face Spaces & Kubernetes guide
```

---

## 5. Local Setup & Reproducibility (`uv`)

```bash
git clone https://github.com/Tanh2k8-123/ecommerce-purchase-intent-mlzc.git
cd ecommerce-purchase-intent-mlzc

# Install locked dependencies in .venv
uv sync

# Optional: re-download official UCI archive & regenerate clean CSV
uv run python data/download_data.py

# Retrain champion LightGBM model (~2 seconds on CPU)
uv run python train.py

# Run automated pytest suite
uv run pytest -v

# Start FastAPI server locally (port 7860)
uv run uvicorn predict:app --host 0.0.0.0 --port 7860

# In another terminal, run live smoke test
uv run python test.py --url http://localhost:7860
```

Interactive Swagger UI is available at `http://localhost:7860/docs`.

---

## 6. Running with Docker

```bash
# Build lean image
docker build -t purchase-intent-api:latest .

# Run container
docker run --rm -p 7860:7860 purchase-intent-api:latest

# Test containerized API
uv run python test.py --url http://localhost:7860
```

### Example `curl` Request & Response

```bash
curl -X POST http://localhost:7860/predict \
  -H "Content-Type: application/json" \
  -d '{
    "administrative": 4,
    "administrative_duration": 120.0,
    "informational": 1,
    "informational_duration": 35.0,
    "product_related": 38,
    "product_related_duration": 1650.0,
    "bounce_rates": 0.002,
    "exit_rates": 0.012,
    "page_values": 42.8,
    "special_day": 0.0,
    "month": "Nov",
    "operating_systems": 2,
    "browser": 2,
    "region": 1,
    "traffic_type": 2,
    "visitor_type": "New_Visitor",
    "weekend": true
  }'
```

```json
{
  "purchase_probability": 0.7369,
  "will_purchase": true,
  "threshold_used": 0.45,
  "marketing_action": "target_with_incentive",
  "model_name": "LightGBM (leaves=15, lr=0.03, mcs=40) + Clickstream Features",
  "latency_ms": 12.8
}
```

---

## 7. Cloud & Kubernetes Deployment

Full instructions for **Render.com (Free Tier)**, **Hugging Face Spaces (Docker)**, and **Kubernetes (`k8s/` with Kind or Docker Desktop K8s)** are provided in [`docs/deploy.md`](docs/deploy.md).

Quick Kubernetes rollout:
```bash
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml
kubectl rollout status deployment/purchase-intent-api
kubectl port-forward service/purchase-intent-service 7860:80
uv run python test.py --url http://localhost:7860
```

---

## 8. Known Limitations & Next Steps
* **Feature availability timing:** `page_values` reflects cumulative session funnel value; in strict real-time streaming, predictions should refresh incrementally after each pageview event.
* **Causal uplift modeling:** Converting high-propensity browsers into incremental profit ideally pairs propensity scoring with A/B-tested **uplift modeling** to isolate true persuadable shoppers.
* **Drift monitoring:** Track conversion probability shift across seasonal transitions (e.g., Q4 Black Friday vs. Q1 baseline) and re-calibrate decision thresholds quarterly.
