import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "financial_weather_weekly.csv")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
TABLES_DIR = os.path.join(BASE_DIR, "outputs", "tables")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.titlesize": 14,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})


def load_dataset():
    if not os.path.exists(PROCESSED_DATA_PATH):
        raise FileNotFoundError(f"Missing {PROCESSED_DATA_PATH}. Run preprocessing first.")
    df = pd.read_csv(PROCESSED_DATA_PATH, index_col=0, parse_dates=True)
    return df


def run_correlation_analysis(df):
    print("\n--- Running Correlation Analysis ---")
    core_cols = [
        "STLFSI4", "NFCI", "ANFCI", "NFCICREDIT", "NFCIRISK", "NFCILEVERAGE",
        "VIXCLS", "DGS10", "DGS2", "T10Y2Y", "DFF", "SOFR",
        "WALCL", "ICSA", "UNRATE", "CPIAUCSL", "DTWEXBGS"
    ]
    avail_cols = [c for c in core_cols if c in df.columns]
    sub_df = df[avail_cols].dropna(subset=["STLFSI4", "NFCI"])

    pearson_corr = sub_df.corr(method="pearson")
    spearman_corr = sub_df.corr(method="spearman")

    pearson_path = os.path.join(TABLES_DIR, "correlation_pearson.csv")
    spearman_path = os.path.join(TABLES_DIR, "correlation_spearman.csv")
    pearson_corr.to_csv(pearson_path)
    spearman_corr.to_csv(spearman_path)
    print(f"Saved Pearson correlations to {pearson_path}")
    print(f"Saved Spearman correlations to {spearman_path}")

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    sns.heatmap(pearson_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0], cbar_kws={"shrink": 0.8})
    axes[0].set_title("Pearson Linear Correlation Matrix")
    
    sns.heatmap(spearman_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1], cbar_kws={"shrink": 0.8})
    axes[1].set_title("Spearman Rank Correlation Matrix")
    
    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, "correlation_matrices.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved correlation figure to {fig_path}")

    return pearson_corr, spearman_corr


def run_stationarity_tests(df):
    print("\n--- Running Augmented Dickey-Fuller (ADF) Stationarity Tests ---")
    series_to_test = [
        "STLFSI4", "NFCI", "ANFCI", "NFCICREDIT", "NFCIRISK", "NFCILEVERAGE",
        "VIXCLS", "DGS10", "DGS2", "T10Y2Y", "DFF", "WALCL", "ICSA", "UNRATE", "CPIAUCSL"
    ]
    results = []

    for col in series_to_test:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if len(series) < 50:
            continue

        adf_level = adfuller(series, autolag="AIC")
        p_val_lvl = adf_level[1]
        is_stat_lvl = "Yes (Stationary)" if p_val_lvl < 0.05 else "No (Non-stationary)"

        diff_series = series.diff().dropna()
        adf_diff = adfuller(diff_series, autolag="AIC")
        p_val_diff = adf_diff[1]
        is_stat_diff = "Yes (Stationary)" if p_val_diff < 0.05 else "No (Non-stationary)"

        results.append({
            "Series": col,
            "Level_ADF_Stat": round(adf_level[0], 4),
            "Level_p_value": round(p_val_lvl, 5),
            "Level_Critical_5%": round(adf_level[4]["5%"], 4),
            "Level_Stationary": is_stat_lvl,
            "Diff_ADF_Stat": round(adf_diff[0], 4),
            "Diff_p_value": round(p_val_diff, 5),
            "Diff_Critical_5%": round(adf_diff[4]["5%"], 4),
            "Diff_Stationary": is_stat_diff
        })

    adf_df = pd.DataFrame(results)
    table_path = os.path.join(TABLES_DIR, "adf_stationarity_results.csv")
    adf_df.to_csv(table_path, index=False)
    print(f"Saved ADF test results to {table_path}")
    print(adf_df[["Series", "Level_p_value", "Level_Stationary", "Diff_p_value", "Diff_Stationary"]])
    return adf_df


def run_acf_pacf_analysis(df):
    print("\n--- Generating ACF & PACF Plots ---")
    for target in ["STLFSI4", "NFCI"]:
        if target not in df.columns:
            continue
        series = df[target].dropna()
        fig, axes = plt.subplots(2, 1, figsize=(12, 7))

        plot_acf(series, lags=52, ax=axes[0], title=f"{target} - Autocorrelation Function (ACF, 52 Weeks)")
        plot_pacf(series, lags=52, ax=axes[1], title=f"{target} - Partial Autocorrelation Function (PACF, 52 Weeks)")

        axes[0].set_xlabel("Lag (Weeks)")
        axes[0].set_ylabel("Autocorrelation")
        axes[1].set_xlabel("Lag (Weeks)")
        axes[1].set_ylabel("Partial Autocorrelation")

        plt.tight_layout()
        fig_path = os.path.join(FIGURES_DIR, f"acf_pacf_{target.lower()}.png")
        plt.savefig(fig_path)
        plt.close()
        print(f"Saved {target} ACF/PACF plot to {fig_path}")


def run_lagged_cross_correlation(df, max_lags=12):
    print("\n--- Running Lagged Cross-Correlation Analysis ---")
    targets = ["STLFSI4", "NFCI"]
    predictors = ["VIXCLS", "T10Y2Y", "ICSA", "DFF"]
    lags = list(range(-max_lags, max_lags + 1))
    
    rows = []
    fig, axes = plt.subplots(len(targets), 1, figsize=(12, 4 * len(targets)), sharex=True)
    if len(targets) == 1:
        axes = [axes]

    for idx, target in enumerate(targets):
        for pred in predictors:
            if pred not in df.columns or target not in df.columns:
                continue
            pair_df = df[[target, pred]].dropna()
            corr_by_lag = []
            for lag in lags:
                if lag < 0:
                    c = pair_df[target].iloc[:lag].corr(pair_df[pred].iloc[-lag:])
                elif lag > 0:
                    c = pair_df[target].iloc[lag:].corr(pair_df[pred].iloc[:-lag])
                else:
                    c = pair_df[target].corr(pair_df[pred])
                corr_by_lag.append(c)
                rows.append({"Target": target, "Predictor": pred, "Lag_Weeks": lag, "Correlation": c})
            
            axes[idx].plot(lags, corr_by_lag, marker="o", label=pred)

        axes[idx].axvline(0, color="black", linestyle="--", alpha=0.7)
        axes[idx].axhline(0, color="gray", linestyle=":", alpha=0.5)
        axes[idx].set_title(f"Cross-Correlation with {target} (Positive Lag = Predictor Leads Target)")
        axes[idx].set_ylabel("Correlation Coefficient")
        axes[idx].legend(loc="upper right")
        axes[idx].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Lag in Weeks (Predictor leads ->)")
    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, "lagged_cross_correlations.png")
    plt.savefig(fig_path)
    plt.close()

    res_df = pd.DataFrame(rows)
    table_path = os.path.join(TABLES_DIR, "lagged_cross_correlations.csv")
    res_df.to_csv(table_path, index=False)
    print(f"Saved lagged cross-correlation results to {table_path}")
    print(f"Saved cross-correlation plot to {fig_path}")
    return res_df


def run_granger_causality(df, max_lag=8):
    print("\n--- Running Granger Causality Tests ---")
    print("NOTE: Granger causality measures predictive precedence, not philosophical/structural causation.")
    
    targets = ["STLFSI4", "NFCI"]
    candidates = ["VIXCLS", "T10Y2Y", "ICSA", "DFF", "WALCL"]
    results = []

    for target in targets:
        for cand in candidates:
            if cand not in df.columns or target not in df.columns:
                continue
            sub_df = df[[target, cand]].dropna()
            if len(sub_df) < 100:
                continue

            try:
                gc_res = grangercausalitytests(sub_df[[target, cand]], maxlag=max_lag)
                for lag, tests in gc_res.items():
                    f_test = tests[0]["ssr_ftest"]
                    p_val = float(f_test[1])
                    results.append({
                        "Target": target,
                        "Candidate_Predictor": cand,
                        "Lag_Weeks": int(lag),
                        "F_Statistic": round(float(f_test[0]), 4),
                        "p_value": round(p_val, 5),
                        "Granger_Causes_at_5%": "Yes" if p_val < 0.05 else "No"
                    })
            except Exception as e:
                print(f"  Error testing {cand} -> {target}: {e}")

    gc_df = pd.DataFrame(results)
    table_path = os.path.join(TABLES_DIR, "granger_causality_results.csv")
    gc_df.to_csv(table_path, index=False)
    print(f"Saved Granger causality test results to {table_path}")
    sig_cases = gc_df[gc_df["Granger_Causes_at_5%"] == "Yes"]
    print(f"Found {len(sig_cases)} significant predictive lag specifications (p < 0.05).")
    return gc_df


def run_vif_analysis(df):
    print("\n--- Running VIF Multicollinearity Analysis ---")
    core_features = ["VIXCLS", "DGS10", "DGS2", "T10Y2Y", "DFF", "ICSA", "UNRATE"]
    avail = [c for c in core_features if c in df.columns]
    clean_df = df[avail].dropna()

    vif_data = []
    for i, col in enumerate(clean_df.columns):
        vif = variance_inflation_factor(clean_df.values, i)
        vif_data.append({
            "Feature": col,
            "VIF": round(vif, 2),
            "Multicollinearity_Severity": "High (>10)" if vif > 10 else ("Moderate (5-10)" if vif > 5 else "Low (<5)")
        })

    vif_df = pd.DataFrame(vif_data)
    table_path = os.path.join(TABLES_DIR, "vif_multicollinearity.csv")
    vif_df.to_csv(table_path, index=False)
    print(f"Saved VIF results to {table_path}")
    print(vif_df)
    return vif_df


def main():
    print("=" * 70)
    print("FINANCIAL WEATHER: STATISTICAL ANALYSIS PIPELINE")
    print("=" * 70)
    df = load_dataset()
    print(f"Loaded processed dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    
    run_correlation_analysis(df)
    run_stationarity_tests(df)
    run_acf_pacf_analysis(df)
    run_lagged_cross_correlation(df)
    run_granger_causality(df)
    run_vif_analysis(df)
    
    print("\n" + "=" * 70)
    print("STATISTICAL ANALYSIS COMPLETE: All tables and figures generated.")
    print("=" * 70)


if __name__ == "__main__":
    main()
