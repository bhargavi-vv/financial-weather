"""
Financial Weather: Master Execution Pipeline
Author: Veerabhadra Bhargavi Vakkalagadda | BITS Pilani, Dubai Campus
Course: Foundations of Data Science

Executes the entire end-to-end data science lifecycle:
1. Real Data Ingestion from FRED (data_collection)
2. Frequency Alignment & Feature Engineering (preprocessing)
3. Exploratory Data Analysis (eda)
4. Econometric Statistical Testing (statistical_analysis)
5. Time-Series Forecasting (forecasting: Naive, ES, ARIMA, VAR)
6. Machine Learning (machine_learning: XGBoost Regressor & Classifier)
7. SHAP Explainability (explainability: Global, Beeswarm, Waterfall, 4 Channels)
8. Attribution Stability (stability: Week-over-week consistency & persistence)
9. Early-Warning Decision Framework (decision_engine: Green/Yellow/Red alerts)
10. Model Evaluation & Robustness Audit (evaluation: Leakage check, ablation)
"""

import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.append(SRC_DIR)


def print_banner(stage_num, stage_name):
    print("\n" + "█" * 78)
    print(f"  STAGE {stage_num}: {stage_name}")
    print("█" * 78 + "\n")


def main():
    total_start = time.time()
    print("*" * 78)
    print("   FINANCIAL WEATHER: EXPLAINABLE EARLY-WARNING SYSTEM")
    print("   Author: Veerabhadra Bhargavi Vakkalagadda")
    print("   Course: Foundations of Data Science | BITS Pilani, Dubai Campus")
    print("*" * 78)

    # Stage 1: Data Collection
    print_banner(1, "REAL HISTORICAL DATA COLLECTION FROM FRED")
    import data_collection
    data_collection.main()

    # Stage 2: Data Preprocessing
    print_banner(2, "DATA PREPROCESSING & FEATURE ENGINEERING")
    import preprocessing
    preprocessing.main()

    # Stage 3: Exploratory Data Analysis
    print_banner(3, "EXPLORATORY DATA ANALYSIS (EDA)")
    import eda
    eda.run_eda()

    # Stage 4: Statistical Analysis
    print_banner(4, "STATISTICAL & ECONOMETRIC ANALYSIS")
    import statistical_analysis
    statistical_analysis.main()

    # Stage 5: Time-Series Forecasting
    print_banner(5, "TIME-SERIES FORECASTING (NAIVE, ES, ARIMA, VAR)")
    import forecasting
    forecasting.main()

    # Stage 6: Machine Learning
    print_banner(6, "MACHINE LEARNING: XGBOOST REGRESSION & CLASSIFICATION")
    import machine_learning
    machine_learning.main()

    # Stage 7: SHAP Explainability
    print_banner(7, "SHAP EXPLAINABILITY & 4-CHANNEL DECOMPOSITION")
    import explainability
    explainability.main()

    # Stage 8: Attribution Stability
    print_banner(8, "ATTRIBUTION STABILITY & PERSISTENCE ENGINE")
    import stability
    stability.main()

    # Stage 9: Decision Engine
    print_banner(9, "EARLY-WARNING DECISION FRAMEWORK (GREEN / YELLOW / RED)")
    import decision_engine
    decision_engine.main()

    # Stage 10: Model Evaluation & Robustness
    print_banner(10, "MODEL EVALUATION, LEAKAGE AUDIT & ABLATION")
    import evaluation
    evaluation.main()

    total_time = round(time.time() - total_start, 2)
    print("\n" + "*" * 78)
    print(f"   FINANCIAL WEATHER PIPELINE SUCCESSFULLY COMPLETED IN {total_time} SECONDS")
    print("   Launch the Interactive Dashboard with:")
    print("   streamlit run dashboard/app.py")
    print("*" * 78 + "\n")


if __name__ == "__main__":
    main()

