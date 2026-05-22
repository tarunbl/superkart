# SuperKart — Retail Sales Forecasting with Deployment

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tarunbl/SuperKart/blob/main/notebooks/SuperKart.ipynb)

## Overview

End-to-end sales forecasting pipeline for a multi-store retail chain. Trains Decision Tree and Random Forest regressors (with GridSearchCV tuning) to predict product-store sales, then deploys the best model as a **Flask REST API** (backend) and **Streamlit UI** (frontend), both containerised with Docker and hosted on Hugging Face Spaces.

## Problem Statement

SuperKart operates across four store locations with varied product mixes. Accurate sales forecasts enable better inventory planning, targeted promotions, and resource allocation — reducing both stockouts and overstock waste.

## Dataset

| File | Size | Details |
|------|------|---------|
| `SuperKart.csv` | 842 KB | Product and store attributes + sales target |

**Target:** `Product_Store_Sales_Total` (continuous, regression)  
**Key predictors:** Product MRP, Allocated Area, Store Type, Store Location Tier, Product Category  
**Split:** 70% train / 30% test (stratified shuffle)

## Models & Results

| Model | R² (Test) | MAPE (Test) |
|-------|-----------|-------------|
| Decision Tree (baseline) | ~0.55 | ~24% |
| Decision Tree (tuned) | ~0.60 | ~22% |
| Random Forest (baseline) | ~0.65 | ~19% |
| **Random Forest (tuned) ⭐** | **0.668** | **18.7%** |

Hyperparameter tuning via GridSearchCV. All models evaluated on RMSE, MAE, R², Adjusted R², and MAPE.

## Key Findings

- **Product MRP** and **Allocated Area** are the strongest sales drivers
- **OUT004** (Medium / Tier 2) drives 53% of total sales; **OUT002** (Small / Tier 3) significantly underperforms
- Fruits & Vegetables and Snack Foods account for 53% of revenue — high-priority categories for inventory optimisation
- Product Weight and Sugar Content show negligible correlation with sales
- Model MAPE of 18.7% is suitable for strategic planning; not granular enough for day-to-day operational forecasting

## Deployment Architecture

```
Notebook  →  joblib.dump(rf_tuned)  →  backend_files/rf_tuned_model.joblib
                                            │
                              Flask API  (backend_files/app.py)
                              POST /v1/predict → {"Sales": <float>}
                                            │
                              Streamlit UI (frontend_files/app.py)
                              tarunbl/SuperKart-Frontend  (HF Spaces)
```

Both services are Dockerised and deployed to [Hugging Face Spaces](https://huggingface.co/tarunbl).

## How to Run

**Option A — Google Colab (recommended)**

Click the badge above. The notebook clones the repo, installs dependencies, and runs the full pipeline.

> Set `HF_TOKEN` as a Colab secret (or `os.environ["HF_TOKEN"]`) before running the deployment cells.

**Option B — local**

```bash
git clone https://github.com/tarunbl/SuperKart.git
cd SuperKart
cp .env.example .env          # add your HF token
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open `notebooks/SuperKart.ipynb` and run all cells sequentially.

## Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| scikit-learn | 1.6.1 | Models, pipeline, GridSearchCV |
| joblib | 1.4.2 | Model serialisation |
| Flask | 2.2.2 | REST API backend |
| Streamlit | 1.45.0 | Interactive UI frontend |
| HuggingFace Hub | 0.34.0 | Space deployment |
| pandas | 2.2.2 | Data wrangling |
| Python | 3.11 | Runtime |

## Project Structure

```
notebooks/    SuperKart.ipynb
src/          course_helpers.py (adj_r2_score, model_performance_regression)
data/raw/     SuperKart.csv
tests/        placeholder
.env.example  HF_TOKEN placeholder
requirements.txt
LICENSE
```

## License

MIT — see [LICENSE](LICENSE). Course utility functions in `src/course_helpers.py` are from the UT Austin ML and AI programme and are not my own work (attributed in the module docstring).
