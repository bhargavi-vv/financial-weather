import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import shap

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "financial_weather_weekly.csv")
MODEL_DIR = os.path.join(BASE_DIR, "outputs", "model_metrics")
SHAP_DIR = os.path.join(BASE_DIR, "outputs", "shap_results")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")

for d in [SHAP_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)

DRIVER_GROUPS = {
    "Credit_Spreads": ["BAMLH0A0HYM2", "BAMLC0A4CBBB", "NFCICREDIT"],
    "Funding_Liquidity": ["SOFR", "DFF", "WALCL"],
    "Equity_Volatility": ["VIXCLS"],
    "Rates_Safe_Asset": ["DGS10", "DGS2", "T10Y2Y", "YC_SLOPE", "DTWEXBGS"]
}


def classify_feature_to_group(feature_name):
    for group, prefixes in DRIVER_GROUPS.items():
        if any(feature_name.startswith(p) for p in prefixes):
            return group
    return "Other_Macro"


def load_model_and_test_data(target_name="STLFSI4"):
    model_path = os.path.join(MODEL_DIR, f"xgb_regressor_{target_name}.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model {model_path} not found. Run machine_learning.py first.")
    model = joblib.load(model_path)

    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    
    target_prefixes = ["STLFSI4", "NFCI", "ANFCI", "NFCICREDIT", "NFCIRISK", "NFCILEVERAGE", "NFCINONFINLEVERAGE"]
    feat_cols = []
    for c in df.columns:
        if any(tag in c for tag in ["_lag", "_roll", "_change", "_std", "slope"]):
            feat_cols.append(c)
        elif not any(c.startswith(tp) for tp in target_prefixes):
            feat_cols.append(c)
            
    for c in df.columns:
        if c.startswith("NFCI") and c != "NFCI" and any(tag in c for tag in ["_lag", "_roll", "_change", "_std"]):
            if c not in feat_cols:
                feat_cols.append(c)

    target_col = f"{target_name}_target_4w"
    df[target_col] = df[target_name].shift(-4)
    clean_df = df[feat_cols + [target_col]].dropna()

    test_df = clean_df.loc[clean_df.index >= "2023-01-01"]
    X_test = test_df[feat_cols]
    y_test = test_df[target_col]
    return model, X_test, y_test, feat_cols


def run_shap_analysis(target_name="STLFSI4"):
    print(f"\n{'='*70}")
    print(f"SHAP EXPLAINABILITY ENGINE: {target_name}")
    print(f"{'='*70}")

    model, X_test, y_test, feat_cols = load_model_and_test_data(target_name)
    print(f"Loaded test set with {X_test.shape[0]} weeks and {X_test.shape[1]} features.")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    shap_df = pd.DataFrame(shap_values.values, index=X_test.index, columns=feat_cols)
    shap_csv_path = os.path.join(SHAP_DIR, f"shap_values_{target_name.lower()}.csv")
    shap_df.to_csv(shap_csv_path)
    print(f"Saved SHAP values matrix to {shap_csv_path}")

    plt.figure(figsize=(10, 6))
    shap.plots.bar(shap_values, max_display=15, show=False)
    plt.title(f"{target_name} 4-Week Forecast — Top 15 Features by Mean |SHAP|")
    plt.tight_layout()
    bar_path = os.path.join(SHAP_DIR, f"shap_bar_{target_name.lower()}.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()
    print(f"Saved SHAP global importance bar plot to {bar_path}")

    plt.figure(figsize=(11, 7))
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title(f"{target_name} 4-Week Forecast — SHAP Beeswarm Summary Plot")
    plt.tight_layout()
    beeswarm_path = os.path.join(SHAP_DIR, f"shap_summary_{target_name.lower()}.png")
    plt.savefig(beeswarm_path, dpi=300)
    plt.close()
    print(f"Saved SHAP beeswarm plot to {beeswarm_path}")

    svb_date = "2023-03-17"
    if svb_date in X_test.index:
        idx = X_test.index.get_loc(svb_date)
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(shap_values[idx], max_display=10, show=False)
        plt.title(f"{target_name} Prediction Breakdown: March 2023 SVB Banking Turmoil")
        plt.tight_layout()
        wf_svb_path = os.path.join(SHAP_DIR, f"shap_waterfall_{target_name.lower()}_svb_2023.png")
        plt.savefig(wf_svb_path, dpi=300)
        plt.close()
        print(f"Saved SVB crisis waterfall plot to {wf_svb_path}")

    calm_date = X_test.index[min(40, len(X_test)-1)].strftime("%Y-%m-%d")
    idx_calm = X_test.index.get_loc(calm_date)
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[idx_calm], max_display=10, show=False)
    plt.title(f"{target_name} Prediction Breakdown: Normal Market Conditions ({calm_date})")
    plt.tight_layout()
    wf_calm_path = os.path.join(SHAP_DIR, f"shap_waterfall_{target_name.lower()}_normal.png")
    plt.savefig(wf_calm_path, dpi=300)
    plt.close()
    print(f"Saved normal conditions waterfall plot to {wf_calm_path}")

    channel_shap = {g: np.zeros(len(X_test)) for g in DRIVER_GROUPS.keys()}
    channel_shap["Other_Macro"] = np.zeros(len(X_test))

    for col in feat_cols:
        group = classify_feature_to_group(col)
        channel_shap[group] += np.abs(shap_df[col].values)

    channel_df = pd.DataFrame(channel_shap, index=X_test.index)
    total_abs_shap = channel_df.sum(axis=1).replace(0, 1)
    channel_pct_df = channel_df.div(total_abs_shap, axis=0) * 100

    channel_csv_path = os.path.join(SHAP_DIR, f"driver_group_contributions_{target_name.lower()}.csv")
    channel_pct_df.to_csv(channel_csv_path)
    print(f"Saved 4-channel driver contributions to {channel_csv_path}")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.stackplot(
        channel_pct_df.index,
        channel_pct_df["Credit_Spreads"],
        channel_pct_df["Funding_Liquidity"],
        channel_pct_df["Equity_Volatility"],
        channel_pct_df["Rates_Safe_Asset"],
        channel_pct_df["Other_Macro"],
        labels=["Credit Spreads", "Funding & Liquidity", "Equity Volatility", "Rates / Yield Curve", "Other Macro"],
        colors=["#d95f02", "#7570b3", "#e7298a", "#1b9e77", "#66a61e"],
        alpha=0.85
    )
    ax.set_title(f"{target_name}: 4-Channel Stress Attribution Over Time (Test Period 2023-Present)")
    ax.set_ylabel("Contribution Share (%)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    stack_path = os.path.join(FIGURES_DIR, f"driver_channel_attribution_{target_name.lower()}.png")
    plt.savefig(stack_path, dpi=300)
    plt.close()
    print(f"Saved driver channel stackplot to {stack_path}")

    return shap_df, channel_pct_df


def main():
    print("=" * 70)
    print("FINANCIAL WEATHER: SHAP EXPLAINABILITY PIPELINE")
    print("=" * 70)
    for target in ["STLFSI4", "NFCI"]:
        try:
            run_shap_analysis(target)
        except Exception as e:
            print(f"Error running SHAP for {target}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print("SHAP EXPLAINABILITY ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

