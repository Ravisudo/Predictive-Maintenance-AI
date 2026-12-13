# Intelligent Multivariate Sensor Analytics for Predictive Maintenance
### 5th Semester Capstone — BCA (AI & Data Science)

![Engine Lifetimes](./reports/01_engine_lifetimes.png)

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Dataset](https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20FD001-orange.svg)](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)
[![Models](https://img.shields.io/badge/Models-RF%20%7C%20GB%20%7C%20MLP-green.svg)](#)

---

## Overview

This project builds a complete **end-to-end Predictive Maintenance AI system** that predicts the **Remaining Useful Life (RUL)** of aircraft turbofan engines using the NASA C-MAPSS FD001 dataset.

Instead of reacting to failures after they occur (reactive maintenance) or maintaining engines on a fixed schedule (preventive maintenance), this system learns degradation patterns from multivariate sensor data and predicts — in advance — exactly how many operational cycles remain before an engine is likely to fail.

---

## Dataset

**NASA C-MAPSS FD001** — Turbofan Engine Degradation Simulation Dataset

| Split     | Engines | Rows   | Description |
|-----------|---------|--------|-------------|
| Train     | 100     | 20,631 | Run-to-failure trajectories |
| Test      | 100     | 13,096 | Observations until unknown cut-off |
| RUL Truth | 100     | 100    | True remaining cycles at test cut-off |

- **26 columns**: unit, cycle, 3 operational settings, 21 sensor readings
- **1 fault mode**, **1 operating condition** (FD001 is the simplest subset)
- **7 constant sensors** identified and removed: sensor_1, 5, 6, 10, 16, 18, 19
- **14 informative sensors** retained for modeling

---

## Project Structure

```
Predictive_Maintenance_AI/
├── data/
│   ├── raw/                      # Original NASA C-MAPSS files
│   │   ├── train_FD001.txt
│   │   ├── test_FD001.txt
│   │   └── RUL_FD001.txt
│   └── processed/                # Feature-engineered datasets
│       ├── train_processed.csv
│       ├── test_processed.csv
│       └── test_predictions.csv
│
├── src/                          # Core ML pipeline
│   ├── config.py                 # Centralized configuration
│   ├── data_loader.py            # Data loading & validation
│   ├── feature_engineering.py    # Feature engineering pipeline
│   ├── train_model.py            # Model training & evaluation
│   └── pipeline.py               # End-to-end orchestrator
│
├── models/                       # Saved model artifacts
│   ├── rf_model.pkl
│   ├── gb_model.pkl
│   ├── mlp_model.pkl
│   ├── feature_scaler.pkl
│   └── feature_names.pkl
│
├── notebooks/                    # Analysis notebooks
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda_quality.ipynb
│   └── 03_feature_engineering_modeling.ipynb
│
├── app/                          # Interactive web dashboard
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── reports/                      # Generated charts & figures
│   ├── 01_engine_lifetimes.png
│   ├── 01_sensor_trends_engine1.png
│   └── ...
│
├── tests/                        # Unit & integration tests
│   └── test_pipeline.py
│
└── requirements.txt
```

---

## Feature Engineering

71 features engineered from 14 raw sensors:

| Feature Type       | Count | Description |
|--------------------|-------|-------------|
| Raw sensors        | 14    | Original normalized readings |
| Rolling Mean (5)   | 14    | 5-cycle rolling mean per engine |
| Rolling Std (5)    | 14    | 5-cycle rolling standard deviation |
| EWMA (span=10)     | 14    | Exponential weighted moving average |
| Diff (rate)        | 14    | First-order difference (rate of change) |
| Cycle Fraction     | 1     | Normalized position in lifecycle |
| **Total**          | **71**| |

- **RUL clipping** at 125 cycles (piecewise-linear target)
- **Engine-level split** to prevent data leakage (80/20 train/val)
- **MinMax scaling** fitted on training set only

---

## Models & Results

Three models trained and evaluated:

| Model               | Val RMSE | Val R² | Val MAE | NASA Score |
|---------------------|----------|--------|---------|------------|
| Random Forest ⭐    | 10.25    | 0.9396 | 6.69    | 5,801      |
| Gradient Boosting   | 10.60    | 0.9354 | 7.03    | 6,260      |
| Neural Network (MLP)| 10.46    | 0.9371 | 7.44    | 6,028      |

**Winner: Random Forest** — best RMSE and NASA Score on validation set.

### NASA Scoring Function
The official evaluation metric penalizes **late predictions more than early ones**:
```
score_i = exp(|e|/10) - 1  if e < 0  (early: conservative)
score_i = exp(|e|/13) - 1  if e >= 0 (late: dangerous)
```
Where `e = predicted_RUL - true_RUL`. Lower is better.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Training Pipeline
```bash
cd src
python pipeline.py
```
This will:
- Load and validate raw data
- Engineer 71 features
- Train 3 models (~5 min)
- Evaluate on validation and test sets
- Save all models to `models/`

### 3. Run Tests
```bash
cd ..
python -m pytest tests/ -v
```

### 4. Open the Dashboard
Simply open `app/index.html` in any modern browser. No server needed.

### 5. Explore Notebooks
```bash
jupyter notebook notebooks/
```

---

## Web Dashboard

The interactive dashboard includes 5 pages:

| Page | Description |
|------|-------------|
| **Overview** | Fleet KPIs, RUL distribution chart, health pie chart, critical alerts |
| **Engine Fleet** | All 100 engines with status, filterable/sortable grid |
| **Sensor Trends** | Sensor readings over engine lifetime for any engine/sensor |
| **Model Performance** | RMSE comparison, predicted vs actual scatter, error distribution |
| **Live Predict** | Interactive sensor sliders → real-time RUL prediction |

---

## Key Findings

1. **7 of 21 sensors are constant** across all engines/cycles — they provide zero predictive signal and are dropped.
2. **Engine lifetimes vary enormously** (128–362 cycles) — fixed maintenance schedules would be highly inefficient.
3. **RUL clipping at 125 cycles** is critical: models cannot distinguish "healthy" from "very healthy" at high RUL values.
4. **Rolling/EWMA features dominate** feature importance — the trend of sensor change matters more than instantaneous values.
5. **R² ≈ 0.94** on validation set — models explain 94% of RUL variance from sensor data alone.

---

## References

- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *PHM 2008*.
- C-MAPSS Dataset: NASA Prognostics Data Repository
- Zheng, S., et al. (2017). Long short-term memory network for remaining useful life estimation. *PHM 2017*.

> *Note: Large processed feature matrices and `.pkl` artifacts (`rf_model.pkl`) are gitignored; run `python src/pipeline.py` to regenerate all local model weights, while `app/index.html` runs standalone in any browser.*

---

## 👤 Author & Connect

**Ravi Kumar** — AI / ML Engineer & Data Analyst  
- **GitHub:** [@Ravisudo](https://github.com/Ravisudo)
- **LinkedIn:** [linkedin.com/in/ravi-kumar-1217b8321](https://www.linkedin.com/in/ravi-kumar-1217b8321/)
- **Email:** raviyadav96440@gmail.com
