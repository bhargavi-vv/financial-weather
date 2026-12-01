"""
Financial Weather: Interactive Risk Early-Warning Dashboard
Author: Veerabhadra Bhargavi Vakkalagadda | BITS Pilani, Dubai Campus
Course: Foundations of Data Science

An explainable financial early-warning dashboard integrating macroeconomic forecasts,
SHAP channel decomposition, attribution stability tracking, and actionable risk decision signals.
"""

import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Financial Weather | Early-Warning System",
    page_icon="⛅",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "financial_weather_weekly.csv")
WARNING_JSON = os.path.join(BASE_DIR, "outputs", "current_warning.json")
FORECASTS_CSV = os.path.join(BASE_DIR, "outputs", "forecasts", "ts_model_forecasts.csv")
METRICS_CSV = os.path.join(BASE_DIR, "outputs", "model_metrics", "ts_forecast_metrics.csv")
SHAP_CHANNEL_STLFSI = os.path.join(BASE_DIR, "outputs", "shap_results", "driver_group_contributions_stlfsi4.csv")
SHAP_CHANNEL_NFCI = os.path.join(BASE_DIR, "outputs", "shap_results", "driver_group_contributions_nfci.csv")
STABILITY_STLFSI = os.path.join(BASE_DIR, "outputs", "tables", "attribution_stability_stlfsi4.csv")
DECISION_RULES_CSV = os.path.join(BASE_DIR, "outputs", "tables", "decision_rules_table.csv")
INVENTORY_CSV = os.path.join(BASE_DIR, "data", "dataset_inventory.csv")
LEAKAGE_CSV = os.path.join(BASE_DIR, "outputs", "tables", "leakage_audit.csv")


@st.cache_data
def load_all_data():
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True) if os.path.exists(DATA_PATH) else pd.DataFrame()
    fc_df = pd.read_csv(FORECASTS_CSV, index_col=0, parse_dates=True) if os.path.exists(FORECASTS_CSV) else pd.DataFrame()
    metrics_df = pd.read_csv(METRICS_CSV) if os.path.exists(METRICS_CSV) else pd.DataFrame()
    shap_stlfsi = pd.read_csv(SHAP_CHANNEL_STLFSI, index_col=0, parse_dates=True) if os.path.exists(SHAP_CHANNEL_STLFSI) else pd.DataFrame()
    stability_stlfsi = pd.read_csv(STABILITY_STLFSI, index_col=0, parse_dates=True) if os.path.exists(STABILITY_STLFSI) else pd.DataFrame()
    inv_df = pd.read_csv(INVENTORY_CSV) if os.path.exists(INVENTORY_CSV) else pd.DataFrame()
    rules_df = pd.read_csv(DECISION_RULES_CSV) if os.path.exists(DECISION_RULES_CSV) else pd.DataFrame()
    leakage_df = pd.read_csv(LEAKAGE_CSV) if os.path.exists(LEAKAGE_CSV) else pd.DataFrame()

    warning_data = {}
    if os.path.exists(WARNING_JSON):
        with open(WARNING_JSON, "r") as f:
            warning_data = json.load(f)

    return df, fc_df, metrics_df, shap_stlfsi, stability_stlfsi, inv_df, rules_df, leakage_df, warning_data


df, fc_df, metrics_df, shap_stlfsi, stability_stlfsi, inv_df, rules_df, leakage_df, warning = load_all_data()

# Sidebar
st.sidebar.image("https://img.icons8.com/clouds/200/financial-growth-analysis.png", width=110)
st.sidebar.title("Financial Weather")
st.sidebar.markdown("**An Explainable Early-Warning System for Systemic Financial Stress**")
st.sidebar.markdown("---")
st.sidebar.markdown("**Author:** Veerabhadra Bhargavi Vakkalagadda")
st.sidebar.markdown("**Institution:** BITS Pilani, Dubai Campus")
st.sidebar.markdown("**Course:** Foundations of Data Science")
st.sidebar.markdown("---")

selected_target = st.sidebar.radio("Select Target Financial Stress Index:", ["STLFSI4 (St. Louis Fed)", "NFCI (Chicago Fed)"])
target_code = "STLFSI4" if "STLFSI4" in selected_target else "NFCI"

st.sidebar.markdown("---")
st.sidebar.info("💡 **Methodology:** Econometric VAR/ARIMA forecasting combined with tree-based ML & SHAP attribution stability checks.")

# Main title banner
st.title("⛅ FINANCIAL WEATHER: Systemic Stress Early-Warning Radar")
st.markdown("Translating macroeconomic and financial market signals into explainable, forward-looking risk management decisions.")

# ==============================================================================
# SECTION 1: Current Financial Conditions & Alert State
# ==============================================================================
st.markdown("### 1. Current Systemic Financial Conditions")

col1, col2, col3, col4, col5 = st.columns([1.2, 1, 1, 1.2, 1.6])

latest_stlfsi = df["STLFSI4"].dropna().iloc[-1] if "STLFSI4" in df.columns else 0.0
prev_stlfsi = df["STLFSI4"].dropna().iloc[-2] if len(df["STLFSI4"].dropna()) > 1 else latest_stlfsi
delta_stlfsi = round(latest_stlfsi - prev_stlfsi, 3)

latest_nfci = df["NFCI"].dropna().iloc[-1] if "NFCI" in df.columns else 0.0
prev_nfci = df["NFCI"].dropna().iloc[-2] if len(df["NFCI"].dropna()) > 1 else latest_nfci
delta_nfci = round(latest_nfci - prev_nfci, 3)

alert_level = warning.get("current_alert_level", "GREEN")
alert_color = warning.get("alert_color", "#2ca02c")
leading_driver = warning.get("leading_stress_driver", "Funding & Liquidity").replace("_", " ")
persistence_wks = warning.get("attribution_persistence_weeks", 0)

with col1:
    st.metric("Latest STLFSI4 (St. Louis Fed)", f"{latest_stlfsi:.3f}", f"{delta_stlfsi:+.3f} w/w", delta_color="inverse")
with col2:
    st.metric("Latest NFCI (Chicago Fed)", f"{latest_nfci:.3f}", f"{delta_nfci:+.3f} w/w", delta_color="inverse")
with col3:
    st.metric("Forecast Horizon", "4 Weeks Ahead", "Forward-looking")
with col4:
    st.metric("Leading Stress Channel", leading_driver, f"Held for {persistence_wks} wks")
with col5:
    badge_html = f"""
    <div style="background-color: {alert_color}; padding: 12px; border-radius: 8px; text-align: center; color: white; font-weight: bold;">
        <span style="font-size: 1.3rem;">ALERT: {alert_level}</span><br>
        <span style="font-size: 0.85rem;">{warning.get('recommended_action', 'Normal monitoring')}</span>
    </div>
    """
    st.markdown(badge_html, unsafe_allow_html=True)

st.markdown("---")

# ==============================================================================
# SECTION 2: Forecasting & Multi-Model Out-of-Sample Evaluation
# ==============================================================================
st.markdown(f"### 2. Time-Series Stress Forecasting: {target_code}")
col_f1, col_f2 = st.columns([3, 1])

with col_f1:
    horizon_opt = st.selectbox("Select Forecast Horizon Ahead:", ["1-Week Ahead", "4-Weeks Ahead", "8-Weeks Ahead"], index=1)
    h_weeks = 1 if "1" in horizon_opt else (4 if "4" in horizon_opt else 8)

    # Historical and forecasted line plot
    fig_fc = go.Figure()
    
    # Historical data (last 3 years)
    hist_sub = df[target_code].dropna().iloc[-150:]
    fig_fc.add_trace(go.Scatter(x=hist_sub.index, y=hist_sub.values, mode="lines", name=f"Actual {target_code}", line=dict(color="#1f77b4", width=2.5)))

    # Out of sample forecasts
    var_col = f"{target_code}_h{h_weeks}w_var"
    arima_col = f"{target_code}_h{h_weeks}w_arima"
    es_col = f"{target_code}_h{h_weeks}w_es"
    naive_col = f"{target_code}_h{h_weeks}w_naive"

    if var_col in fc_df.columns:
        fig_fc.add_trace(go.Scatter(x=fc_df.index, y=fc_df[var_col], mode="lines", name=f"VAR Forecast ({h_weeks}w)", line=dict(color="#d62728", dash="dash", width=2)))
    if arima_col in fc_df.columns:
        fig_fc.add_trace(go.Scatter(x=fc_df.index, y=fc_df[arima_col], mode="lines", name=f"ARIMA Forecast ({h_weeks}w)", line=dict(color="#9467bd", dash="dot", width=1.8)))
    if naive_col in fc_df.columns:
        fig_fc.add_trace(go.Scatter(x=fc_df.index, y=fc_df[naive_col], mode="lines", name="Naive Persistence", line=dict(color="#7f7f7f", dash="dashdot", width=1.5)))

    fig_fc.add_hline(y=0, line_dash="dash", line_color="black", annotation_text="0 = Historical Average Stress")
    fig_fc.update_layout(title=f"{target_code}: Out-of-Sample Forecast vs Actual Real-World Data (2023-Present)", xaxis_title="Date", yaxis_title=f"{target_code} Index Level", height=420, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig_fc, use_container_width=True)

with col_f2:
    st.markdown("**Model Evaluation Metrics**")
    if not metrics_df.empty:
        sub_metrics = metrics_df[(metrics_df["Target"] == target_code) & (metrics_df["Horizon_Weeks"] == h_weeks)]
        st.dataframe(sub_metrics[["Model", "MAE", "RMSE"]].sort_values("MAE"), hide_index=True)
    st.caption("ℹ️ Evaluated on strictly out-of-sample data (2023+). Chronological split ensures zero future lookahead bias.")

st.markdown("---")

# ==============================================================================
# SECTION 3: Driver Decomposition (SHAP Explainability)
# ==============================================================================
st.markdown("### 3. SHAP Stress Driver Channel Decomposition")
col_s1, col_s2 = st.columns([2, 1])

with col_s1:
    shap_data = shap_stlfsi if target_code == "STLFSI4" else pd.read_csv(SHAP_CHANNEL_NFCI, index_col=0, parse_dates=True)
    if not shap_data.empty:
        # Stacked area chart of 4 driver channels over time
        fig_area = go.Figure()
        channels = ["Credit_Spreads", "Funding_Liquidity", "Equity_Volatility", "Rates_Safe_Asset", "Other_Macro"]
        colors_map = {"Credit_Spreads": "#d95f02", "Funding_Liquidity": "#7570b3", "Equity_Volatility": "#e7298a", "Rates_Safe_Asset": "#1b9e77", "Other_Macro": "#66a61e"}
        
        for ch in channels:
            if ch in shap_data.columns:
                fig_area.add_trace(go.Scatter(
                    x=shap_data.index, y=shap_data[ch],
                    mode="lines", stackgroup="one",
                    name=ch.replace("_", " "),
                    line=dict(color=colors_map.get(ch, "#999999"))
                ))
        fig_area.update_layout(title=f"Evolution of Stress Attribution Across 4 Channels ({target_code})", xaxis_title="Date", yaxis_title="Attribution Share (%)", height=380, legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig_area, use_container_width=True)

with col_s2:
    st.markdown("**Latest Attribution Share**")
    if not shap_data.empty:
        latest_shares = shap_data.iloc[-1]
        fig_pie = px.pie(
            values=latest_shares.values,
            names=[c.replace("_", " ") for c in latest_shares.index],
            title="Current Week Channel Contribution",
            hole=0.4,
            color_discrete_sequence=["#d95f02", "#7570b3", "#e7298a", "#1b9e77", "#66a61e"]
        )
        fig_pie.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# ==============================================================================
# SECTION 4: Attribution Stability Tracking
# ==============================================================================
st.markdown("### 4. Attribution Stability & Persistence Engine")
st.markdown("Checking whether the identified stress drivers hold week-over-week or fluctuate as noise.")

col_st1, col_st2 = st.columns([2, 1])

with col_st1:
    if not stability_stlfsi.empty:
        fig_stab = go.Figure()
        fig_stab.add_trace(go.Scatter(
            x=stability_stlfsi.index, y=stability_stlfsi["Attribution_Stability_Score"],
            mode="lines", name="Stability Score (0-100)", line=dict(color="#2ca02c", width=2.2)
        ))
        fig_stab.add_trace(go.Scatter(
            x=stability_stlfsi.index, y=stability_stlfsi["Top5_Feature_Overlap"] * 100,
            mode="lines", name="Top-5 Feature Overlap (%)", line=dict(color="#ff7f0e", dash="dot")
        ))
        fig_stab.add_hline(y=70, line_dash="dash", line_color="gray", annotation_text="Robust Stability Threshold (70)")
        fig_stab.update_layout(title="Week-over-Week Explanation Stability Score", xaxis_title="Date", yaxis_title="Score (0-100)", height=350)
        st.plotly_chart(fig_stab, use_container_width=True)

with col_st2:
    if not stability_stlfsi.empty:
        avg_score = stability_stlfsi["Attribution_Stability_Score"].mean()
        high_stab_pct = (stability_stlfsi["Attribution_Stability_Score"] >= 70).mean() * 100
        avg_overlap = stability_stlfsi["Top5_Feature_Overlap"].mean() * 100
        
        st.metric("Avg Attribution Stability Score", f"{avg_score:.1f} / 100")
        st.metric("Weeks with Robust Stability (>=70)", f"{high_stab_pct:.1f}%")
        st.metric("Top-5 Feature Consistency", f"{avg_overlap:.1f}%")
        st.caption("A high score indicates that the machine learning model is identifying persistent structural drivers rather than transient weekly statistical artifacts.")

st.markdown("---")

# ==============================================================================
# SECTION 5: Business Early-Warning Decision Framework
# ==============================================================================
st.markdown("### 5. Early-Warning Decision Framework & Operational Response")

col_d1, col_d2 = st.columns([1.5, 1])

with col_d1:
    st.markdown("**Formal Decision Rules & Transition Criteria**")
    if not rules_df.empty:
        st.dataframe(rules_df[["Alert_Level", "State_Name", "Stress_Forecast_Condition", "Attribution_Persistence_Condition", "Operational_Action"]], hide_index=True)

with col_d2:
    st.markdown("**Current Automated System Evaluation**")
    st.info(f"""
    **Current Alert Level:** {alert_level}  
    **Leading Stress Channel:** {leading_driver}  
    **Attribution Persistence:** {persistence_wks} Consecutive Weeks  
    **Rationale:** {warning.get('decision_rationale', 'Normal market conditions prevailing.')}  
    **Action Mandate:** {warning.get('recommended_action', 'Continue standard monitoring.')}
    """)
    st.warning("⚠️ **Governance Disclaimer:** Alerts are analytical decision-support signals for risk committees and portfolio managers, not financial advice or automated algorithmic trading execution.")

st.markdown("---")

# ==============================================================================
# SECTION 6: Data Transparency & Audit Trail
# ==============================================================================
st.markdown("### 6. Data Transparency, Leakage Audit & Reproducibility")

col_t1, col_t2 = st.columns([1, 1])

with col_t1:
    st.markdown("**Ingested Historical Datasets (Official FRED Sources)**")
    if not inv_df.empty:
        st.dataframe(inv_df[["series_id", "name", "frequency", "start_date", "end_date", "n_obs", "status"]].head(10), hide_index=True)
        st.caption(f"Total series tracked: {len(inv_df)} public FRED datasets. Zero fabricated data.")

with col_t2:
    st.markdown("**Data Leakage & Integrity Audit Checklist**")
    if not leakage_df.empty:
        st.dataframe(leakage_df[["Audit_Question", "Pass_Status"]], hide_index=True)

st.markdown("---")
st.markdown("#### Project Metadata & Submission Information")
st.caption("Financial Weather | Foundations of Data Science Final Project | BITS Pilani, Dubai Campus | Author: Veerabhadra Bhargavi Vakkalagadda")

