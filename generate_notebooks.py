"""
Generates all 9 submission-ready Jupyter Notebooks for the Financial Weather project.
"""

import os
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

NOTEBOOKS = [
    {
        "filename": "01_Data_Collection.ipynb",
        "title": "01: Data Collection & FRED API Ingestion",
        "desc": "Automated download of 20 real historical macroeconomic and financial time series from official Federal Reserve (FRED) endpoints.",
        "code": """import os
import sys
import pandas as pd

sys.path.append(os.path.abspath('../src'))
import data_collection

# Ingest all 20 FRED series and verify catalog
inventory_df = data_collection.collect_all_datasets()
inventory_df.head(10)
"""
    },
    {
        "filename": "02_Data_Preprocessing.ipynb",
        "title": "02: Data Preprocessing & Feature Engineering",
        "desc": "Weekly Friday-alignment, publication-aware forward filling for monthly indicators (preventing look-ahead bias), and causal feature engineering (lags, rolling stats, changes).",
        "code": """import os
import sys
import pandas as pd

sys.path.append(os.path.abspath('../src'))
import preprocessing

# Run end-to-end preprocessing pipeline
preprocessing.main()

# Load processed weekly dataset
df = pd.read_csv('../data/processed/financial_weather_weekly.csv', index_col=0, parse_dates=True)
print(f"Processed Dataset Shape: {df.shape}")
print(f"Date Range: {df.index.min().date()} to {df.index.max().date()}")
df[['STLFSI4', 'NFCI', 'VIXCLS', 'T10Y2Y', 'ICSA']].tail()
"""
    },
    {
        "filename": "03_EDA.ipynb",
        "title": "03: Exploratory Data Analysis & Historical Crisis Analysis",
        "desc": "Summary statistics, distributions, time series trajectories, correlation matrices, and comparative deep-dives into 2008 GFC, 2020 COVID, and 2023 SVB banking turmoil.",
        "code": """import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath('../src'))
import eda

# Run EDA analysis and save figures
eda.run_eda()

# Display generated summary statistics
stats = pd.read_csv('../outputs/tables/summary_statistics.csv', index_col=0)
stats.head(15)
"""
    },
    {
        "filename": "04_Statistical_Analysis.ipynb",
        "title": "04: Econometric Testing: ADF, Granger Causality & VIF",
        "desc": "Augmented Dickey-Fuller stationarity testing, ACF/PACF autocorrelation diagnostics, lagged cross-correlations, Granger causality, and VIF multicollinearity checks.",
        "code": """import os
import sys
import pandas as pd

sys.path.append(os.path.abspath('../src'))
import statistical_analysis

# Run statistical battery
statistical_analysis.main()

# Inspect stationarity results
adf_df = pd.read_csv('../outputs/tables/adf_stationarity_results.csv')
print("Stationarity (ADF Tests):")
display(adf_df.head(10))

# Inspect VIF
vif_df = pd.read_csv('../outputs/tables/vif_multicollinearity.csv')
print("Multicollinearity (VIF):")
display(vif_df)
"""
    },
    {
        "filename": "05_Time_Series_Forecasting.ipynb",
        "title": "05: Time-Series Stress Forecasting (ARIMA, VAR, ES)",
        "desc": "Rigorous out-of-sample stress forecasting comparing Naive Baseline, Holt's Exponential Smoothing, ARIMA(2,0,2), and Vector Autoregression (VAR) across 1w, 4w, and 8w horizons.",
        "code": """import os
import sys
import pandas as pd

sys.path.append(os.path.abspath('../src'))
import forecasting

# Run forecasting models on chronological train/test split
forecasting.main()

# Display comparative test metrics
metrics_df = pd.read_csv('../outputs/model_metrics/ts_forecast_metrics.csv')
display(metrics_df)
"""
    },
    {
        "filename": "06_XGBoost_Model.ipynb",
        "title": "06: Machine Learning: XGBoost Regression & Classification",
        "desc": "Nonlinear stress forecasting with XGBoost regressor and elevated-stress classifiers (zero-crossing & 75th percentile). Chronological validation and Logistic Regression comparison.",
        "code": """import os
import sys
import pandas as pd

sys.path.append(os.path.abspath('../src'))
import machine_learning

# Train and evaluate XGBoost models
reg_models, clf_models = machine_learning.main()

# View classification metrics
clf_df = pd.read_csv('../outputs/model_metrics/classification_metrics.csv')
display(clf_df)
"""
    },
    {
        "filename": "07_SHAP_Explainability.ipynb",
        "title": "07: SHAP Explainability & 4-Channel Stress Attribution",
        "desc": "TreeExplainer SHAP attribution: global feature importance, beeswarm summary, local waterfall crisis decompositions, and mapping into 4 core stress channels.",
        "code": """import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath('../src'))
import explainability

# Run SHAP attribution pipeline
explainability.main()

# Display driver contributions for STLFSI4
channel_df = pd.read_csv('../outputs/shap_results/driver_group_contributions_stlfsi4.csv', index_col=0, parse_dates=True)
channel_df.tail(10)
"""
    },
    {
        "filename": "08_Attribution_Stability.ipynb",
        "title": "08: Attribution Stability & Persistence Tracking",
        "desc": "Testing whether the model's explanations remain consistent over time: week-over-week rank correlation, top-5 feature overlap, and persistence tracking.",
        "code": """import os
import sys
import pandas as pd

sys.path.append(os.path.abspath('../src'))
import stability

# Compute attribution stability metrics
stability.main()

# Inspect stability metrics
stab_df = pd.read_csv('../outputs/tables/attribution_stability_stlfsi4.csv', index_col=0, parse_dates=True)
stab_df.tail(10)
"""
    },
    {
        "filename": "09_Final_Evaluation.ipynb",
        "title": "09: Decision Framework, Leakage Audit & Final Evaluation",
        "desc": "Implementation of Green/Yellow/Red risk warning framework, formal 6-point leakage audit, feature ablation study, and historical crisis detection verification.",
        "code": """import os
import sys
import json
import pandas as pd

sys.path.append(os.path.abspath('../src'))
import decision_engine
import evaluation

# Execute decision framework and evaluation
decision_engine.main()
evaluation.main()

# Load and display current risk alert state
with open('../outputs/current_warning.json', 'r') as f:
    current_warning = json.load(f)

print("Current System Alert State:")
for k, v in current_warning.items():
    print(f"  {k}: {v}")

# Display leakage audit
leakage_df = pd.read_csv('../outputs/tables/leakage_audit.csv')
display(leakage_df)
"""
    }
]


def create_ipynb(title, desc, code):
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# Financial Weather: {title}\n",
                f"**Author:** Veerabhadra Bhargavi Vakkalagadda | BITS Pilani, Dubai Campus\n",
                f"**Course:** Foundations of Data Science Final Project\n\n",
                f"### Overview\n",
                f"{desc}\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.splitlines()]
        }
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    return nb


def main():
    for nb_info in NOTEBOOKS:
        nb_path = os.path.join(NOTEBOOKS_DIR, nb_info["filename"])
        nb_content = create_ipynb(nb_info["title"], nb_info["desc"], nb_info["code"])
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb_content, f, indent=2)
        print(f"Created notebook: {nb_info['filename']}")
    print(f"\nAll {len(NOTEBOOKS)} notebooks created successfully in {NOTEBOOKS_DIR}")


if __name__ == "__main__":
    main()

