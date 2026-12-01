# Financial Weather: Executive Results Summary & Research Findings

**Project Title:** FINANCIAL WEATHER: An Explainable Early-Warning System for Financial Stress  
**Author:** Veerabhadra Bhargavi Vakkalagadda  
**Academic Affiliation:** BITS Pilani, Dubai Campus (Third-Year Mathematics and Computing)  
**Course:** Foundations of Data Science Final Project  

---

## 1. Executive Summary

Financial stress does not announce itself through a single alarm. Rather, systemic financial deterioration manifests across distinct, interacting stress channels: credit risk premiums, bank funding liquidity, equity market volatility, and safe-asset flight. 

This project built an end-to-end, empirical early-warning system using 20 real historical macroeconomic and financial time series downloaded from official Federal Reserve (FRED) endpoints spanning over 50 years (1971 to 2026). The system pairs econometric forecasting (VAR, ARIMA, Holt's Exponential Smoothing) with nonlinear machine learning (XGBoost), explains individual model forecasts using SHAP (SHapley Additive exPlanations), verifies the persistence of those explanations via an Attribution Stability Engine, and translates these signals into an actionable **GREEN / YELLOW / RED** decision-support alert system.

---

## 2. Core Research Question & Synthesis Table

| Research Question | Method Used | Actual Empirical Finding | Quantitative Evidence |
|---|---|---|---|
| **RQ1: Target Complementarity** — Do STLFSI4 and NFCI capture complementary dimensions of financial stress? | Correlation analysis, scatter regression, historical crisis tracking | **Strong agreement during major crises, distinct nuances during sector-specific shocks.** STLFSI4 responds rapidly to market-based volatility; NFCI captures broader credit, leverage, and nonfinancial conditions. | Pearson $r = +0.8550$, Spearman $\rho = +0.5809$, sign agreement = 72.34% (1,717 weeks). During 2008 GFC, STLFSI4 peaked at 9.678 and NFCI at 3.088; during March 2023 SVB turmoil, STLFSI4 rose to 1.137 while NFCI remained at -0.149 amid localized bank funding pressure. |
| **RQ2: Predictive Early Warning** — Do macroeconomic and market indicators lead financial stress indices? | Augmented Dickey-Fuller (ADF) tests, Lagged cross-correlation (-12 to +12 weeks), Granger causality | **Yes, past financial indicators provide statistically significant early-warning signals.** VIX, yield curve inversion (T10Y2Y), initial claims (ICSA), and Fed Funds (DFF) Granger-cause stress indices at 1 to 8-week lags. | 56 of 80 bivariate Granger causality specifications statistically significant ($p < 0.05$). VIX cross-correlation with STLFSI4 remains above $r = 0.805$ across leads. |
| **RQ3: Econometric Forecasting** — Can time-series models beat a naive persistence baseline out-of-sample? | Chronological split (train to 2022-12-30, n=1,514; test 2023–2026, n=203), VAR, ARIMA(2,0,2), Exponential Smoothing, Naive Baseline | **VAR jointly modeling STLFSI4 and NFCI outperforms the naive baseline and univariate models** at 1-week horizon; forecast uncertainty expands naturally as horizon extends from 1w to 8w. | At $h=1$ week: STLFSI4 VAR MAE = 0.1362 (RMSE 0.1959) vs Naive MAE = 0.1438 (RMSE 0.2186); NFCI VAR MAE = 0.0014 (RMSE 0.0017) vs Naive MAE = 0.0075 (RMSE 0.0096). |
| **RQ4: Nonlinear Machine Learning** — Does XGBoost provide reliable 4-week-ahead stress classification? | XGBoost Regressor & Classifier with chronological split (cutoff 2023-01-01, n=199 test weeks), Logistic Regression baseline | **XGBoost separates benign conditions from zero-crossing stress better than linear logistic regression**, though rare extreme tail spikes limit p75 precision. | XGBoost ROC-AUC = 0.6513 (PR-AUC = 0.0506) for STLFSI4 zero-crossing classification, outperforming Logistic Regression (ROC-AUC = 0.6154). |
| **RQ5: Model Explainability** — Which stress channels dominate model forecasts? | SHAP TreeExplainer (n=144 complete test weeks, 2024–2026) decomposed into 4 conceptual channels: Credit, Funding, Volatility, Rates | **No single channel explains all stress.** Rates/Yield Curve and Equity Volatility dominate STLFSI4, whereas Funding & Liquidity and Rates dominate NFCI. | STLFSI4 mean attribution: Rates/Safe Asset (33.1%), Equity Volatility (26.8%), Funding & Liquidity (15.6%); NFCI mean attribution: Funding & Liquidity (28.7%), Rates (26.5%), Equity Volatility (23.5%). |
| **RQ6: Attribution Stability** — Do model explanations remain consistent over time or flip as noise? | Week-over-week Spearman rank correlation, Top-5 feature overlap, persistence tracking | **Explanations exhibit high temporal persistence rather than random noise.** Over 76% of weeks maintain the same leading driver for $\ge 3$ consecutive weeks. | Average Attribution Stability Score = 86.6 / 100 for STLFSI4 (77.8% $\ge 3$w persistence, 77.6% top-5 overlap); 91.4 / 100 for NFCI (76.4% $\ge 3$w persistence, 97.8% top-5 overlap). |
| **RQ7: Actionable Decision Framework** — Can model outputs be converted into operational alerts? | Green / Yellow / Red transition matrix combining forecast level, probability, and attribution persistence | **Successfully distinguishes persistent systemic build-ups (Red Alert) from transient market jitters (Yellow Watch).** | Backtest (2024–2026) issued 138 GREEN / 6 YELLOW alerts on STLFSI4 and 144 GREEN on NFCI without false RED escalations; live alert (2026-10-23) is GREEN. |

---

## 3. Key Crisis Episode Comparative Analysis

The real historical data confirms the foundational thesis presented in Slide 3 of the project proposal: **different financial crises display fundamentally different anatomy in the data.**

1. **2008 Global Financial Crisis:**
   - *Nature:* Systemic solvency, mortgage credit, and interbank collapse.
   - *Data Evidence:* Extreme simultaneous spikes across all indicators: STLFSI4 peak = **9.678** (Oct 10, 2008), NFCI peak = **3.088** (Nov 28, 2008), VIX peak = **79.13** (Oct 24, 2008).

2. **March 2020 COVID-19 Pandemic Shock:**
   - *Nature:* Exogenous health shock, sudden market liquidity freeze, rapid Fed intervention.
   - *Data Evidence:* Acute volatility spike (VIX peak = **66.04** on Mar 20, 2020), STLFSI4 peak = **5.639** (Mar 20, 2020), NFCI peak = **0.306** (Apr 3, 2020). However, the episode was V-shaped and normalized within months due to immediate central bank facilities.

3. **March 2023 US Banking Turmoil (SVB, Signature, First Republic):**
   - *Nature:* Asset-liability mismatch, uninsured deposit runs, and funding liquidity stress.
   - *Data Evidence:* STLFSI4 rose to **1.137** (Mar 17, 2023) amid severe yield curve inversion (T10Y2Y = **-1.06%**), while VIX rose modestly to **25.51** and NFCI remained at **-0.149**. A traditional model monitoring only broad corporate credit spreads would have underestimated bank-funding stress. The Financial Weather system's funding/rates channels and yield curve inversion signal captured the pressure.

---

## 4. Academic & Practical Risk Implications

- **For Bank Risk Managers:** Provides forward-looking visibility into *which* risk desk requires hedging (credit vs duration vs liquidity), avoiding costly across-the-board de-risking.
- **For Supervisors & Regulators:** Offers a transparent, audit-compliant early-warning indicator that does not rely on opaque "black box" decisions.
- **Methodological Integrity:** Zero data fabrication, full chronological out-of-sample validation, zero look-ahead bias, and explicit acknowledgment of mechanical overlap between composite indices and their financial components.

