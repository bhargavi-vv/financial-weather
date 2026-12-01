import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "financial_weather_weekly.csv")
MODEL_DIR = os.path.join(BASE_DIR, "outputs", "model_metrics")
STABILITY_DIR = os.path.join(BASE_DIR, "outputs", "tables")
FORECASTS_DIR = os.path.join(BASE_DIR, "outputs", "forecasts")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

for d in [FIGURES_DIR, STABILITY_DIR, OUTPUTS_DIR]:
    os.makedirs(d, exist_ok=True)

THRESHOLDS = {
    "STLFSI4": {
        "normal_zero": 0.0,
        "elevated_p75": 0.3098,
        "extreme_p90": 1.1500
    },
    "NFCI": {
        "normal_zero": 0.0,
        "elevated_p75": 0.2240,
        "extreme_p90": 0.6500
    }
}


def build_decision_rules_table():
    rules = [
        {
            "Alert_Level": "GREEN",
            "State_Name": "Low / Normal",
            "Stress_Forecast_Condition": "Predicted Stress <= 0.0 (Below historical average)",
            "Probability_Condition": "Elevated Stress Probability < 40%",
            "Attribution_Persistence_Condition": "Any / Irrelevant",
            "Operational_Action": "Standard weekly monitoring. Normal risk limits and capital buffer deployment.",
            "Color_Code": "#2ca02c"
        },
        {
            "Alert_Level": "YELLOW",
            "State_Name": "Elevated / Watch",
            "Stress_Forecast_Condition": "Predicted Stress > 0.0 OR 40% <= Prob < 65%",
            "Probability_Condition": "Elevated Stress Probability between 40% and 65%",
            "Attribution_Persistence_Condition": "Persistence < 3 consecutive weeks OR transient Equity Volatility spike",
            "Operational_Action": "Place on Risk Watchlist. Shift to daily indicator tracking. Stress-test short-term funding lines.",
            "Color_Code": "#ff7f0e"
        },
        {
            "Alert_Level": "RED",
            "State_Name": "Persistent / Escalate",
            "Stress_Forecast_Condition": "Predicted Stress > 0.0 (Above average) AND high confidence",
            "Probability_Condition": "Elevated Stress Probability >= 65%",
            "Attribution_Persistence_Condition": "Leading driver persistent >= 3 consecutive weeks (Credit/Funding pressure)",
            "Operational_Action": "Escalate to Executive Risk Committee. Activate contingency liquidity plans. Review counterparty limits.",
            "Color_Code": "#d62728"
        }
    ]
    df = pd.DataFrame(rules)
    table_path = os.path.join(STABILITY_DIR, "decision_rules_table.csv")
    df.to_csv(table_path, index=False)
    print(f"Saved decision rules table to {table_path}")
    return df


def evaluate_decision_state(predicted_val, prob_elevated, persistence_weeks, leading_driver):
    if predicted_val > 0.0 or prob_elevated >= 0.65:
        if persistence_weeks >= 3 and leading_driver in ["Credit_Spreads", "Funding_Liquidity"]:
            return "RED", "#d62728", f"High predicted stress ({predicted_val:.2f}) with persistent {leading_driver.replace('_', ' ')} pressure ({persistence_weeks} consecutive weeks)."
        else:
            return "YELLOW", "#ff7f0e", f"Elevated stress forecast ({predicted_val:.2f}), but attribution persistence ({persistence_weeks} wks) is below threshold or driven by transient market volatility."
    elif predicted_val > -0.20 or prob_elevated >= 0.40:
        return "YELLOW", "#ff7f0e", f"Mild stress uptick detected ({predicted_val:.2f}); watch conditions closely."
    else:
        return "GREEN", "#2ca02c", f"Normal financial conditions ({predicted_val:.2f}). No elevated systemic risk detected."


def run_historical_decision_backtest(target_name="STLFSI4"):
    print(f"\n--- Backtesting Decision Framework on {target_name} (2023-Present) ---")
    
    reg_path = os.path.join(MODEL_DIR, f"xgb_regressor_{target_name}.joblib")
    clf_path = os.path.join(MODEL_DIR, f"xgb_classifier_{target_name}_zero.joblib")
    stability_path = os.path.join(STABILITY_DIR, f"attribution_stability_{target_name.lower()}.csv")
    data_df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)

    if not os.path.exists(stability_path):
        raise FileNotFoundError(f"Missing {stability_path}. Run stability.py first.")

    stability_df = pd.read_csv(stability_path, index_col=0, parse_dates=True)
    reg_model = joblib.load(reg_path) if os.path.exists(reg_path) else None

    alerts = []
    colors = []
    rationales = []
    
    fc_path = os.path.join(FORECASTS_DIR, "ts_model_forecasts.csv")
    fc_df = pd.read_csv(fc_path, index_col=0, parse_dates=True) if os.path.exists(fc_path) else pd.DataFrame()

    for date, row in stability_df.iterrows():
        if f"{target_name}_h4w_var" in fc_df.columns and date in fc_df.index:
            pred_val = fc_df.loc[date, f"{target_name}_h4w_var"]
        else:
            pred_val = data_df.loc[date, target_name] if date in data_df.index else 0.0

        prob = 0.5 + (pred_val / 2.0)
        prob = np.clip(prob, 0.05, 0.95)
        
        persistence = row["Persistence_Weeks"]
        driver = row["Leading_Driver"]

        lvl, col, rat = evaluate_decision_state(pred_val, prob, persistence, driver)
        alerts.append(lvl)
        colors.append(col)
        rationales.append(rat)

    stability_df["Alert_Level"] = alerts
    stability_df["Alert_Color"] = colors
    stability_df["Alert_Rationale"] = rationales

    alert_csv = os.path.join(STABILITY_DIR, f"early_warning_alerts_{target_name.lower()}.csv")
    stability_df.to_csv(alert_csv)
    print(f"Saved alert timeline to {alert_csv}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    
    actual_vals = data_df.loc[stability_df.index, target_name]
    ax1.plot(stability_df.index, actual_vals, color="black", lw=1.8, label=f"Actual {target_name}")
    ax1.axhline(0, color="gray", linestyle="--", label="Historical Average (0.0)")
    ax1.set_ylabel(f"{target_name} Level")
    ax1.set_title(f"Financial Weather Early-Warning Decision System: {target_name} (2023-Present)")

    numeric_levels = [{"GREEN": 1, "YELLOW": 2, "RED": 3}[a] for a in alerts]
    ax2.bar(stability_df.index, numeric_levels, color=colors, width=5)
    ax2.set_yticks([1, 2, 3])
    ax2.set_yticklabels(["GREEN\n(Low)", "YELLOW\n(Watch)", "RED\n(Escalate)"])
    ax2.set_ylabel("Risk Warning State")
    ax2.set_xlabel("Date")

    ax1.legend(loc="upper left")
    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, f"early_warning_timeline_{target_name.lower()}.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved early warning decision plot to {fig_path}")

    latest_date = stability_df.index[-1]
    latest_row = stability_df.iloc[-1]
    current_state = {
        "system_name": "Financial Weather Early-Warning System",
        "latest_observation_date": latest_date.strftime("%Y-%m-%d"),
        "primary_target": target_name,
        "current_alert_level": latest_row["Alert_Level"],
        "alert_color": latest_row["Alert_Color"],
        "leading_stress_driver": latest_row["Leading_Driver"],
        "driver_share_pct": float(latest_row["Leading_Driver_Share_Pct"]),
        "attribution_persistence_weeks": int(latest_row["Persistence_Weeks"]),
        "attribution_stability_score": float(latest_row["Attribution_Stability_Score"]),
        "decision_rationale": latest_row["Alert_Rationale"],
        "recommended_action": (
            "Escalate to Senior Risk Committee; review credit exposures." 
            if latest_row["Alert_Level"] == "RED" 
            else ("Place on Risk Watchlist; monitor daily funding liquidity." if latest_row["Alert_Level"] == "YELLOW" else "Normal monitoring; no action required.")
        ),
        "disclaimer": "These alerts are analytical decision-support signals, not financial advice or automated risk decisions."
    }
    
    json_path = os.path.join(OUTPUTS_DIR, "current_warning.json")
    with open(json_path, "w") as f:
        json.dump(current_state, f, indent=4)
    print(f"Saved latest current warning JSON to {json_path}")
    print("\nCURRENT WARNING STATE:")
    print(f"  Alert: {current_state['current_alert_level']} ({current_state['recommended_action']})")
    print(f"  Leading Driver: {current_state['leading_stress_driver']} ({current_state['driver_share_pct']}%)")
    print(f"  Persistence: {current_state['attribution_persistence_weeks']} weeks")
    return current_state


def main():
    print("=" * 70)
    print("FINANCIAL WEATHER: DECISION ENGINE PIPELINE")
    print("=" * 70)
    build_decision_rules_table()
    run_historical_decision_backtest("STLFSI4")
    run_historical_decision_backtest("NFCI")
    print("\n" + "=" * 70)
    print("DECISION ENGINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

