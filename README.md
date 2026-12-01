# FINANCIAL WEATHER
### An Explainable Early-Warning System for Systemic Financial Stress

**Author:** Veerabhadra Bhargavi Vakkalagadda  
**Academic Affiliation:** BITS Pilani, Dubai Campus (Third-Year B.E. Mathematics and Computing)  
**Course:** Foundations of Data Science Final Project  
**Repository Directory:** `Financial_Weather/`

---

## 1. Project Overview & Central Thesis

Financial institutions monitor hundreds of macroeconomic and financial indicators, yet decision-makers frequently face a fundamental dilemma: **predictions alone do not tell risk managers what to do.** Traditional warning models alert risk committees only when financial plumbing is already failing, and generic "black box" machine learning models fail to explain *which* specific channel is driving stress or whether that signal is persistent or transient.

**The Central Research Question:**
> *"Can publicly available financial and macroeconomic indicators provide reliable early-warning signals of rising financial stress, and can those signals be explained and translated into actionable risk-management decisions?"*

The **Financial Weather** system addresses this research gap by establishing an end-to-end analytical framework:
1. **Multi-Target Grounding:** Tracks two complementary Federal Reserve stress measures — the market-sensitive **STLFSI4** (St. Louis Fed Financial Stress Index) and the broad credit/leverage-based **NFCI** (Chicago Fed National Financial Conditions Index).
2. **Real Historical Data:** 20 verified macroeconomic and market series downloaded directly from FRED (1971–2026), with zero fabricated or simulated data.
3. **Econometric Time-Series Forecasting:** Evaluates Naive Persistence, Holt's Exponential Smoothing, ARIMA(2,0,2), and Vector Autoregression (VAR) across 1, 4, and 8-week horizons.
4. **Nonlinear Machine Learning:** Trains XGBoost regressors and elevated-stress classifiers with strict chronological splitting (no shuffling, zero look-ahead bias).
5. **SHAP Explainability:** Decomposes complex tree predictions into 4 distinct, economically grounded risk channels: Credit Spreads, Funding Liquidity, Equity Volatility, and Rates / Yield Curve.
6. **Attribution Stability Engine:** Assesses whether feature rankings persist week-over-week or fluctuate as noise, solving the critical gap between explanation and policy action.
7. **Operational Decision Framework:** Translates model forecasts and persistence metrics into clear **GREEN (Low)**, **YELLOW (Watch)**, and **RED (Escalate)** alert states.

---

## 2. Project Architecture & Pipeline

```mermaid
flowchart TD
    A["Official FRED Ingestion<br/>20 Macroeconomic Series (1971-2026)"] --> B["Preprocessing & Feature Engineering<br/>Friday Alignment, Pub-lag ffill, Causal Lags"]
    B --> C["Exploratory Data Analysis<br/>Crisis Profiles: 2008, 2020, 2023"]
    B --> D["Econometric Diagnostics<br/>ADF Unit Root, ACF/PACF, Granger Causality, VIF"]
    C --> E["Time-Series Forecasting<br/>VAR, ARIMA, Holt's ES vs Naive Baseline"]
    D --> E
    B --> F["XGBoost Machine Learning<br/>4w Continuous & Binary Stress Classification"]
    F --> G["SHAP TreeExplainer<br/>4-Channel Stress Attribution"]
    G --> H["Attribution Stability Engine<br/>Week-over-Week Rank Correlation & Persistence"]
    E --> I["Early-Warning Decision Engine<br/>GREEN / YELLOW / RED Alert State"]
    H --> I
    I --> J["Interactive Streamlit Dashboard<br/>Real-Time Risk Monitoring Radar"]
```

---

## 3. Directory Structure

```text
Financial_Weather/
│
├── data/
│   ├── raw/                       # 20 raw CSV downloads from FRED
│   ├── processed/                 # Merged weekly dataset & missing value report
│   ├── metadata/                  # Official FRED citations (dataset_sources.md)
│   ├── dataset_inventory.csv      # 20-series inventory & download URLs
│   └── data_dictionary.csv        # Explanatory dictionary for all 118 features
│
├── notebooks/                     # 9 submission-ready Jupyter Notebooks
│   ├── 01_Data_Collection.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_Statistical_Analysis.ipynb
│   ├── 05_Time_Series_Forecasting.ipynb
│   ├── 06_XGBoost_Model.ipynb
│   ├── 07_SHAP_Explainability.ipynb
│   ├── 08_Attribution_Stability.ipynb
│   └── 09_Final_Evaluation.ipynb
│
├── src/                           # Complete, modular Python implementation
│   ├── data_collection.py         # Official FRED endpoint downloader
│   ├── preprocessing.py           # Alignment, leakage prevention, feature creation
│   ├── eda.py                     # Summary statistics & crisis visualizer
│   ├── statistical_analysis.py    # ADF tests, Granger causality, VIF
│   ├── forecasting.py             # Naive, ES, ARIMA, VAR multi-horizon models
│   ├── machine_learning.py        # XGBoost regression and classification
│   ├── explainability.py          # SHAP TreeExplainer & 4-channel decomposition
│   ├── stability.py               # Attribution stability & persistence engine
│   ├── decision_engine.py         # Green/Yellow/Red policy matrix
│   └── evaluation.py              # 6-point leakage audit & ablation study
│
├── dashboard/
│   └── app.py                     # Streamlit + Plotly interactive early-warning radar
│
├── outputs/
│   ├── figures/                   # Publication-quality charts (.png)
│   ├── tables/                    # Computed econometric tables (.csv)
│   ├── forecasts/                 # Out-of-sample forecast trajectories (.csv)
│   ├── model_metrics/             # Trained models (.joblib) & evaluation metrics
│   ├── shap_results/              # SHAP values, beeswarm, & channel contributions
│   └── current_warning.json       # Live automated risk alert state
│
├── reports/                       # Academic project reports
│   ├── build_final_report.py      # Automated ReportLab + DOCX report builder
│   ├── final_report.docx          # University-level thesis document
│   └── final_report.pdf           # Formatted PDF publication
│
├── requirements.txt               # Pinned Python package dependencies
├── results_summary.md             # Key empirical findings & synthesis table
├── main.py                        # Master pipeline orchestrator
└── README.md                      # Comprehensive documentation
```

---

## 4. Setup & Execution Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.12 64-bit on Windows)
- Git (optional)

### Step 1: Install Dependencies
Open PowerShell or your terminal in the `Financial_Weather/` directory:
```powershell
pip install -r requirements.txt
```

### Step 2: Run the Complete End-to-End Pipeline
Execute the master runner to collect raw data, preprocess, compute statistics, fit models, generate SHAP values, and evaluate decision rules:
```powershell
python main.py
```
*Note: All output tables (`outputs/tables/`), figures (`outputs/figures/`), forecasts (`outputs/forecasts/`), and model weights (`outputs/model_metrics/`) will be populated automatically.*

### Step 3: Launch the Interactive Risk Dashboard
Start the Streamlit application:
```powershell
streamlit run dashboard/app.py
```
The dashboard will open automatically in your default browser at `http://localhost:8501`.

---

## 5. Key Empirical Results & Findings

1. **Target Complementarity (STLFSI4 vs NFCI):**
   - High Pearson correlation ($r = +0.8550$, Spearman $\rho = +0.5809$) and 72.34% directional sign agreement across 1,717 overlapping weeks (1993–2026).
   - During the March 2023 US Banking Turmoil, STLFSI4 jumped to 1.137 amid yield-curve inversion (-1.06%) while NFCI remained at -0.149 — proving that monitoring a single indicator produces false confidence during bank-funding runs.
2. **Econometric Forecasting:**
   - Vector Autoregression (VAR) modeling STLFSI4 and NFCI jointly outperformed univariate baselines at $h=1$ week (STLFSI4 MAE: 0.1362 vs Naive: 0.1438; NFCI MAE: 0.0014 vs Naive: 0.0075).
3. **Attribution Stability:**
   - Over 76% of evaluated weeks exhibited driver persistence $\ge 3$ consecutive weeks (77.8% STLFSI4, 76.4% NFCI), with an average Attribution Stability Score of **86.6 / 100** for STLFSI4 and **91.4 / 100** for NFCI. Model explanations are structural rather than weekly statistical noise.
4. **Leakage Audit:**
   - 100% verified across all 6 formal criteria: strict chronological splitting, causal rolling windows, training-derived percentiles, zero lookahead bias, and explicit component-ablation analysis.

---

## 6. Regulatory & Risk Governance Disclaimer

> **IMPORTANT DISCLAIMER:**  
> The early-warning signals, probabilities, and recommendations produced by the Financial Weather system are analytical decision-support tools developed for educational, academic, and risk-management research purposes. They do not constitute investment advice, legal mandates, or automated algorithmic trading execution. Financial institutions must integrate these signals into a broader, committee-governed enterprise risk framework.

