# 🌱 EcoDyePredict: ML-Based Prediction of Dye Removal from Wastewater

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-008080.svg)](https://xgboost.readthedocs.io/)

An end-to-end Machine Learning web application that predicts how efficiently **Pumpkin Seed Husk (PSH)** (`Cucurbita pepo`) removes synthetic dyes from textile wastewater under different operational conditions.

---

## 🎯 What Does EcoDyePredict Do?

Textile and dyeing industries generate wastewater containing synthetic dyes whose removal typically demands expensive treatment processes. **Pumpkin seed husk (PSH)** is a low-cost agricultural byproduct capable of adsorbing dyes from aqueous solution.

EcoDyePredict models removal efficiency across 5 operating parameters for 3 dyes (**Methylene Blue**, **Crystal Violet**, and **Congo Red**):

| Parameter | Unit | Description | Dataset Range |
|---|---|---|---|
| **pH** | — | Acidity / basicity of wastewater solution | 2.01 – 12.00 |
| **PSH Dosage** | g/L | Amount of pumpkin seed husk adsorbent | 0.50 – 9.99 |
| **Initial Concentration** | mg/L | Initial dye concentration | 10 – 200 |
| **Contact Time** | min | Reactor / shaker contact duration | 10 – 180 |
| **Temperature** | °C | Solution operating temperature | 20 – 60 |

**Target:** `Removal_Efficiency_percent` (`removal_pct`) — Predicted dye removal (%) with live minimum-dosage optimization.

---

## 🏆 Model Benchmarks (Final 1,000-Row Dataset)

All models are trained using a strict **80/20 train/test split** with **5-fold cross-validation (`GridSearchCV`) restricted to training folds**:

| Dye | Dye Class | Clean Rows | Best Model | **CV $R^2$** | **Test $R^2$** | **Test RMSE** | **Test MAE** |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Methylene Blue** | Cationic (Thiazine) | 334 | **XGBoost** | 0.940 | **0.966** | 3.14% | 2.59% |
| **Crystal Violet** | Cationic (Triarylmethane) | 336 | **XGBoost** | 0.935 | **0.954** | 3.32% | 2.66% |
| **Congo Red** | Anionic (Benzidine Diazo) | 330 | **XGBoost** | 0.951 | **0.932** | 4.17% | 3.24% |

*(Algorithms benchmarked per dye: Linear Regression, Decision Tree Regressor, Random Forest Regressor, and XGBoost Regressor.)*

---

## 💻 Streamlit App Features

- **Tab 1 — 🎯 Predict & Optimize:** Tune the 5 input sliders, inspect predicted removal %, and compute the minimum PSH dosage (`g/L`) needed to hit a target removal efficiency.
- **Tab 2 — 📊 Model Comparison:** Compare CV $R^2$, Test $R^2$, RMSE, and MAE across Linear Regression, Decision Tree, Random Forest, and XGBoost.
- **Tab 3 — 🔍 Scientific Insights:** Inspect permutation feature importance, held-out parity plots, and interactive pH sensitivity curves.
- **Tab 4 — 📖 Dataset & Methodology:** View dye adsorption mechanisms, summary statistics, clean rows preview, and CSV export.

---

## 🚀 Quickstart

### Windows (1-Click Scripts)
```cmd
setup.bat            :: Creates virtual environment and installs dependencies
1_train_models.bat   :: Preprocesses dataset and trains models for all 3 dyes
2_run_app.bat        :: Launches the Streamlit application
```

### macOS / Linux / Manual
```bash
git clone https://github.com/VK-10-9/EcoDyePredict.git
cd EcoDyePredict

python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt

python src/train_all_dyes.py
streamlit run app.py
```

### Run Automated Tests
```bash
pytest -v
```

---

## 📁 Repository Structure

```text
EcoDyePredict/
├── app.py                                   # Streamlit web application
├── vercel.json                              # Vercel static web deployment config
├── requirements.txt                         # Python dependencies
├── setup.bat                                # Windows environment setup
├── 1_train_models.bat                       # Windows pipeline & training runner
├── 2_run_app.bat                            # Windows Streamlit launcher
├── public/                                  # Static web frontend for Vercel
│   ├── index.html                           # Interactive 4-tab web dashboard
│   ├── styles.css                           # Dashboard styles
│   ├── app.js                               # Client-side XGBoost & Plotly charts
│   └── data/models_bundle.json              # Exported trees, metrics & dataset
├── data/
│   ├── EcoDyePredict_synthetic_dataset.csv  # Final 1,000-row dataset
│   └── processed/                           # Cleaned per-dye splits & summaries
├── models/
│   ├── dye_registry.json                    # Active registry of trained dyes
│   ├── best_model.joblib                    # Default active model (Methylene Blue)
│   ├── metrics.json                         # Default active metrics
│   └── <dye_slug>/                          # Per-dye best_model.joblib & metrics.json
├── notebooks/
│   └── EcoDyePredict_Analysis.ipynb         # EDA, parity plots & dosage curves
├── src/
│   ├── config.py                            # Shared paths, schemas & dye metadata
│   ├── export_web.py                        # Exports trained models to public/data/
│   ├── preprocess.py                        # Validation, normalization & splitting
│   ├── train.py                             # 5-fold CV training & evaluation
│   └── train_all_dyes.py                    # Multi-dye training orchestrator
└── tests/
    └── test_pipeline.py                     # Automated unit & integration tests
```
