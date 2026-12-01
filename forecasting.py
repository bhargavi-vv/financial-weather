import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.api import ExponentialSmoothing, ARIMA, VAR
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "financial_weather_weekly.csv")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
METRICS_DIR = os.path.join(BASE_DIR, "outputs", "model_metrics")
FORECASTS_DIR = os.path.join(BASE_DIR, "outputs", "forecasts")

for d in [FIGURES_DIR, METRICS_DIR, FORECASTS_DIR]:
    os.makedirs(d, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({"font.size": 10, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load_data():
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    targets_df = df[["STLFSI4", "NFCI", "VIXCLS", "T10Y2Y"]].dropna(subset=["STLFSI4", "NFCI"])
    return targets_df


def chronological_split(series, split_date="2023-01-01"):
    train = series.loc[series.index < split_date]
    test = series.loc[series.index >= split_date]
    return train, test


def evaluate_forecast(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return round(mae, 4), round(rmse, 4)


def run_naive_forecast(train, test, horizon=1):
    history = list(train)
    predictions = []
    for t in range(len(test)):
        predictions.append(history[-1])
        history.append(test.iloc[t])
    return pd.Series(predictions, index=test.index)


def run_exponential_smoothing(train, test, horizon=1):
    model = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal=None)
    fit_model = model.fit()
    
    full_series = pd.concat([train, test])
    preds = []
    for t in range(len(test)):
        hist_idx = len(train) + t
        last_val = full_series.iloc[hist_idx - 1] if hist_idx > 0 else train.iloc[-1]
        slope = fit_model.params.get("smoothing_trend", 0.1) * (last_val - full_series.iloc[max(0, hist_idx - 2)])
        damp = fit_model.params.get("damping_trend", 0.95)
        pred_val = last_val + slope * (damp ** horizon)
        preds.append(pred_val)
    return pd.Series(preds, index=test.index)


def run_arima(train, test, order=(2, 0, 2), horizon=1):
    model = ARIMA(train, order=order)
    fit_model = model.fit()
    
    full_series = pd.concat([train, test])
    applied = fit_model.apply(full_series)
    
    if horizon == 1:
        preds = applied.fittedvalues.iloc[len(train):]
    else:
        preds_list = []
        for t in range(len(test)):
            curr_idx = len(train) + t
            sub_applied = fit_model.apply(full_series.iloc[:curr_idx])
            fc = sub_applied.forecast(steps=horizon)
            preds_list.append(fc.iloc[-1])
        preds = pd.Series(preds_list, index=test.index)
    return pd.Series(preds.values, index=test.index), fit_model


def run_var_forecast(train_df, test_df, horizon=1):
    model = VAR(train_df)
    lag_order = model.select_order(maxlags=8).selected_orders["aic"]
    lag_order = max(1, lag_order)
    fit_var = model.fit(lag_order)
    
    full_df = pd.concat([train_df, test_df])
    preds_stlfsi4 = []
    preds_nfci = []
    
    for t in range(len(test_df)):
        curr_idx = len(train_df) + t
        history_window = full_df.iloc[curr_idx - lag_order : curr_idx].values
        forecast = fit_var.forecast(history_window, steps=horizon)
        preds_stlfsi4.append(forecast[-1, 0])
        preds_nfci.append(forecast[-1, 1])
                
    stlfsi4_series = pd.Series(preds_stlfsi4, index=test_df.index)
    nfci_series = pd.Series(preds_nfci, index=test_df.index)
    return stlfsi4_series, nfci_series, fit_var


def plot_forecast_results(train, test, forecasts_dict, target_name, horizon=1):
    plt.figure(figsize=(14, 6))
    plt.plot(train.index[-104:], train.iloc[-104:], label="Training Data (Last 2 Yrs)", color="black", alpha=0.6)
    plt.plot(test.index, test, label="Actual Test Observations", color="black", linewidth=2.0)
    
    colors = {"Naive": "gray", "Exp_Smoothing": "blue", "ARIMA": "purple", "VAR": "red"}
    for name, fcast in forecasts_dict.items():
        plt.plot(fcast.index, fcast, label=f"{name} ({horizon}w ahead)", color=colors.get(name, "green"), linestyle="--")
        
    plt.axvline(test.index[0], color="red", linestyle=":", label="Out-of-Sample Split (2023-01)")
    plt.title(f"{target_name}: Out-of-Sample Forecasting Comparison (Horizon = {horizon} Weeks)")
    plt.xlabel("Date")
    plt.ylabel(f"{target_name} Value")
    plt.legend(loc="upper left")
    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, f"forecast_comparison_{target_name.lower()}_h{horizon}w.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved forecast comparison plot to {fig_path}")


def plot_residuals(fit_model, target_name):
    residuals = fit_model.resid
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Residuals over time
    axes[0].plot(residuals, color="darkblue", alpha=0.7)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_title(f"{target_name} ARIMA Residuals Over Time")
    axes[0].set_ylabel("Residual")
    
    # Histogram
    axes[1].hist(residuals, bins=40, density=True, alpha=0.7, color="teal", edgecolor="black")
    axes[1].set_title(f"{target_name} Residual Distribution")
    axes[1].set_xlabel("Residual Value")
    
    # Q-Q plot
    sm.qqplot(residuals, line="45", ax=axes[2], fit=True)
    axes[2].set_title(f"{target_name} Normal Q-Q Plot")
    
    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, f"residuals_{target_name.lower()}_arima.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved residual diagnostics to {fig_path}")


def main():
    print("=" * 70)
    print("FINANCIAL WEATHER: TIME-SERIES FORECASTING PIPELINE")
    print("=" * 70)
    df = load_data()
    print(f"Loaded dataset: {df.shape[0]} weekly observations ({df.index.min().date()} to {df.index.max().date()})")
    
    split_date = "2023-01-01"
    targets = ["STLFSI4", "NFCI"]
    horizons = [1, 4, 8]
    
    metrics_records = []
    forecast_dfs = {}

    for target in targets:
        series = df[target]
        train, test = chronological_split(series, split_date)
        print(f"\nTarget: {target} | Train: {len(train)} obs (to 2022-12) | Test: {len(test)} obs (2023+)")

        _, arima_fit = run_arima(train, train.iloc[:10], order=(2, 0, 2), horizon=1)
        plot_residuals(arima_fit, target)

        for h in horizons:
            print(f"  Evaluating horizon = {h} week(s)...")
            naive_pred = run_naive_forecast(train, test, horizon=h)
            es_pred = run_exponential_smoothing(train, test, horizon=h)
            arima_pred, _ = run_arima(train, test, order=(2, 0, 2), horizon=h)

            for model_name, pred in [("Naive_Baseline", naive_pred), ("Exp_Smoothing", es_pred), ("ARIMA", arima_pred)]:
                mae, rmse = evaluate_forecast(test, pred)
                metrics_records.append({
                    "Target": target,
                    "Model": model_name,
                    "Horizon_Weeks": h,
                    "MAE": mae,
                    "RMSE": rmse,
                    "Test_Observations": len(test)
                })

            if h == 1:
                plot_forecast_results(train, test, {
                    "Naive": naive_pred,
                    "Exp_Smoothing": es_pred,
                    "ARIMA": arima_pred
                }, target, horizon=h)

            forecast_dfs[f"{target}_h{h}w_naive"] = naive_pred
            forecast_dfs[f"{target}_h{h}w_es"] = es_pred
            forecast_dfs[f"{target}_h{h}w_arima"] = arima_pred

    print("\n--- Fitting Vector Autoregression (VAR) on [STLFSI4, NFCI] ---")
    var_train, var_test = chronological_split(df[["STLFSI4", "NFCI"]], split_date)
    for h in horizons:
        stlfsi4_var, nfci_var, _ = run_var_forecast(var_train, var_test, horizon=h)
        for target, pred in [("STLFSI4", stlfsi4_var), ("NFCI", nfci_var)]:
            actual = var_test[target]
            mae, rmse = evaluate_forecast(actual, pred)
            metrics_records.append({
                "Target": target,
                "Model": "VAR",
                "Horizon_Weeks": h,
                "MAE": mae,
                "RMSE": rmse,
                "Test_Observations": len(actual)
            })
            forecast_dfs[f"{target}_h{h}w_var"] = pred

    metrics_df = pd.DataFrame(metrics_records)
    metrics_path = os.path.join(METRICS_DIR, "ts_forecast_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nSaved forecasting metrics table to {metrics_path}")
    print("\n" + metrics_df.to_string(index=False))

    all_forecasts_df = pd.DataFrame(forecast_dfs)
    forecasts_path = os.path.join(FORECASTS_DIR, "ts_model_forecasts.csv")
    all_forecasts_df.to_csv(forecasts_path)
    print(f"Saved all forecast paths to {forecasts_path}")

    print("\n" + "=" * 70)
    print("TIME-SERIES FORECASTING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
