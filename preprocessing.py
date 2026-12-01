import os
import sys
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_DIR, "data", "processed")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

DAILY_SERIES = [
    "BAMLH0A0HYM2", "BAMLC0A4CBBB", "VIXCLS", "DGS10", "DGS2",
    "T10Y2Y", "DFF", "SOFR", "DTWEXBGS",
]

WEEKLY_SERIES = [
    "STLFSI4", "NFCI", "ANFCI", "NFCICREDIT", "NFCIRISK",
    "NFCILEVERAGE", "NFCINONFINLEVERAGE", "WALCL", "ICSA",
]

MONTHLY_SERIES = [
    "UNRATE", "CPIAUCSL",
]

ALL_SERIES = DAILY_SERIES + WEEKLY_SERIES + MONTHLY_SERIES

TARGET_SERIES = [
    "STLFSI4", "NFCI", "ANFCI", "NFCICREDIT", "NFCIRISK",
    "NFCILEVERAGE", "NFCINONFINLEVERAGE",
]

PREDICTOR_SERIES = [s for s in ALL_SERIES if s not in TARGET_SERIES]

VOLATILITY_SERIES = ["VIXCLS", "BAMLH0A0HYM2", "BAMLC0A4CBBB"]

CHANGE_SERIES = ["BAMLH0A0HYM2", "BAMLC0A4CBBB", "VIXCLS", "DGS10", "DGS2", "T10Y2Y"]

KEY_SERIES_ROLLING = [
    "VIXCLS", "BAMLH0A0HYM2", "BAMLC0A4CBBB", "DGS10", "DGS2",
    "T10Y2Y", "DFF", "SOFR", "DTWEXBGS", "WALCL", "ICSA",
]

LAG_WEEKS = [1, 2, 4, 8]

ROLLING_MEAN_WINDOWS = [4, 8, 12]

ROLLING_STD_WINDOWS = [4, 8]

MONTHLY_PUB_LAG_DAYS = 30

def load_raw_series(series_id):
    filepath = os.path.join(RAW_DIR, f"{series_id}.csv")
    if not os.path.exists(filepath):
        print(f"  ⚠ Raw file not found: {filepath}")
        return None

    try:
        df = pd.read_csv(filepath, dtype=str)
        
        date_cols = [c for c in df.columns if c.strip().lower() in ["date", "observation_date"]]
        date_col = date_cols[0] if date_cols else df.columns[0]
        val_cols = [c for c in df.columns if c != date_col]
        val_col = val_cols[0] if val_cols else df.columns[1]

        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

        df[val_col] = df[val_col].replace(".", np.nan)
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")

        df = df.dropna(subset=[date_col])

        df = df.set_index(date_col)
        df.index.name = "date"

        result = df[val_col].rename(series_id)
        return result

    except Exception as e:
        print(f"  ✗ Error loading {series_id}: {e}")
        return None


def detect_duplicates(series, series_id):
    if series is None:
        return None
    
    dupes = series.index.duplicated(keep=False)
    n_dupes = dupes.sum()
    if n_dupes > 0:
        print(f"  ⚠ {series_id}: {n_dupes} duplicate date entries found — keeping last value")
        series = series[~series.index.duplicated(keep="last")]
    return series

def daily_to_weekly(series):
    if series is None:
        return None
    series = series.sort_index()
    weekly = series.resample("W-FRI").last()
    return weekly


def weekly_to_friday(series):
    if series is None:
        return None
    series = series.sort_index()
    weekly = series.resample("W-FRI").last()
    return weekly


def monthly_to_weekly_pub_aware(series, pub_lag_days=MONTHLY_PUB_LAG_DAYS):
    if series is None:
        return None

    series = series.sort_index()

    pub_records = []
    for date_val, value in series.items():
        if pd.isna(value):
            continue
        month_end = date_val + pd.offsets.MonthEnd(0)
        pub_date = month_end + timedelta(days=pub_lag_days)
        pub_records.append((pub_date, value))

    if not pub_records:
        return None

    pub_dates, pub_values = zip(*pub_records)
    pub_series = pd.Series(pub_values, index=pd.DatetimeIndex(pub_dates), name=series.name)
    pub_series = pub_series.sort_index()

    start = pub_series.index.min()
    end = max(pub_series.index.max(), datetime.now())
    weekly_dates = pd.date_range(start=start, end=end, freq="W-FRI")

    weekly = pub_series.reindex(weekly_dates, method=None)
    weekly = weekly.ffill()
    weekly.index.name = "date"

    return weekly

def merge_all_series():
    print("\n" + "=" * 60)
    print("LOADING AND ALIGNING SERIES")
    print("=" * 60)

    aligned = {}
    missing_report = {}
    skipped = []

    print("\n--- Daily series (→ weekly last obs) ---")
    for sid in DAILY_SERIES:
        raw = load_raw_series(sid)
        if raw is None:
            skipped.append(sid)
            continue
        raw = detect_duplicates(raw, sid)
        weekly = daily_to_weekly(raw)
        aligned[sid] = weekly
        n_missing = int(weekly.isna().sum())
        missing_report[sid] = {"raw_obs": len(raw), "weekly_obs": len(weekly), "missing": n_missing}
        print(f"  {sid}: {len(raw)} daily → {len(weekly)} weekly, {n_missing} missing")

    print("\n--- Weekly series (→ Friday alignment) ---")
    for sid in WEEKLY_SERIES:
        raw = load_raw_series(sid)
        if raw is None:
            skipped.append(sid)
            continue
        raw = detect_duplicates(raw, sid)
        weekly = weekly_to_friday(raw)
        aligned[sid] = weekly
        n_missing = int(weekly.isna().sum())
        missing_report[sid] = {"raw_obs": len(raw), "weekly_obs": len(weekly), "missing": n_missing}
        print(f"  {sid}: {len(raw)} raw → {len(weekly)} weekly, {n_missing} missing")

    print("\n--- Monthly series (→ weekly with pub-aware ffill) ---")
    for sid in MONTHLY_SERIES:
        raw = load_raw_series(sid)
        if raw is None:
            skipped.append(sid)
            continue
        raw = detect_duplicates(raw, sid)
        weekly = monthly_to_weekly_pub_aware(raw)
        if weekly is not None:
            aligned[sid] = weekly
            n_missing = int(weekly.isna().sum())
            missing_report[sid] = {"raw_obs": len(raw), "weekly_obs": len(weekly), "missing": n_missing}
            print(f"  {sid}: {len(raw)} monthly → {len(weekly)} weekly (pub-lag={MONTHLY_PUB_LAG_DAYS}d), {n_missing} missing")
        else:
            skipped.append(sid)

    if skipped:
        print(f"\n⚠ Skipped series (no data): {', '.join(skipped)}")

    if not aligned:
        print("ERROR: No series loaded. Cannot proceed.")
        sys.exit(1)

    print("\n--- Merging all series ---")
    merged = pd.DataFrame(aligned)
    merged.index.name = "date"
    merged = merged.sort_index()

    target_starts = []
    for t in TARGET_SERIES:
        if t in merged.columns:
            first_valid = merged[t].first_valid_index()
            if first_valid is not None:
                target_starts.append(first_valid)
    
    if target_starts:
        trim_start = min(target_starts)
        merged = merged.loc[trim_start:]
        print(f"  Trimmed to start at {trim_start.strftime('%Y-%m-%d')} (earliest target series start)")

    print(f"  Merged shape: {merged.shape}")
    print(f"  Date range: {merged.index.min().strftime('%Y-%m-%d')} to {merged.index.max().strftime('%Y-%m-%d')}")

    return merged, missing_report, skipped

def engineer_features(df):
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    feature_descriptions = []

    for col in df.columns:
        feature_descriptions.append((col, f"Raw weekly value of {col}"))

    print("\n  Creating lagged features ...")
    available_predictors = [p for p in PREDICTOR_SERIES if p in df.columns]
    for sid in available_predictors:
        for lag in LAG_WEEKS:
            col_name = f"{sid}_lag{lag}w"
            df[col_name] = df[sid].shift(lag)
            feature_descriptions.append((col_name, f"{sid} lagged by {lag} week(s)"))

    print(f"    {len(available_predictors)} predictors × {len(LAG_WEEKS)} lags = {len(available_predictors) * len(LAG_WEEKS)} lag features")

    print("  Creating rolling mean features ...")
    available_key = [s for s in KEY_SERIES_ROLLING if s in df.columns]
    count_rm = 0
    for sid in available_key:
        for window in ROLLING_MEAN_WINDOWS:
            col_name = f"{sid}_rmean{window}w"
            df[col_name] = df[sid].rolling(window=window, min_periods=max(1, window // 2)).mean()
            feature_descriptions.append((col_name, f"{sid} rolling mean over {window} weeks"))
            count_rm += 1
    print(f"    {count_rm} rolling mean features")

    print("  Creating rolling std features ...")
    available_vol = [s for s in VOLATILITY_SERIES if s in df.columns]
    count_rs = 0
    for sid in available_vol:
        for window in ROLLING_STD_WINDOWS:
            col_name = f"{sid}_rstd{window}w"
            df[col_name] = df[sid].rolling(window=window, min_periods=max(1, window // 2)).std()
            feature_descriptions.append((col_name, f"{sid} rolling std dev over {window} weeks"))
            count_rs += 1
    print(f"    {count_rs} rolling std features")

    print("  Creating weekly change features ...")
    available_change = [s for s in CHANGE_SERIES if s in df.columns]
    count_ch = 0
    for sid in available_change:
        col_name = f"{sid}_wchg"
        df[col_name] = df[sid].diff(1)
        feature_descriptions.append((col_name, f"{sid} week-over-week change"))
        count_ch += 1
    print(f"    {count_ch} weekly change features")

    print("  Creating yield curve slope ...")
    if "DGS10" in df.columns and "DGS2" in df.columns:
        df["YC_SLOPE_10Y2Y"] = df["DGS10"] - df["DGS2"]
        feature_descriptions.append(("YC_SLOPE_10Y2Y", "Yield curve slope: 10Y minus 2Y Treasury rate (computed)"))
        print("    YC_SLOPE_10Y2Y = DGS10 - DGS2")
    else:
        print("    ⚠ Skipped: DGS10 or DGS2 not available")

    total_features = len(df.columns)
    print(f"\n  Total columns after feature engineering: {total_features}")

    return df, feature_descriptions

def save_processed_data(df):
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    output_path = os.path.join(PROCESSED_DIR, "financial_weather_weekly.csv")
    df.to_csv(output_path, index=True)
    print(f"\n✓ Processed data saved to {output_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Date range: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    return output_path


def save_data_dictionary(feature_descriptions):
    dict_path = os.path.join(DATA_DIR, "data_dictionary.csv")
    dd = pd.DataFrame(feature_descriptions, columns=["column_name", "description"])
    dd.to_csv(dict_path, index=False)
    print(f"✓ Data dictionary saved to {dict_path} ({len(dd)} entries)")
    return dict_path


def save_missing_value_report(df, missing_report, skipped):
    report_path = os.path.join(PROCESSED_DIR, "missing_value_report.csv")
    
    rows = []
    for col in df.columns:
        total = len(df)
        n_missing = int(df[col].isna().sum())
        n_present = total - n_missing
        pct_missing = round(100.0 * n_missing / total, 2) if total > 0 else 0.0
        first_valid = df[col].first_valid_index()
        last_valid = df[col].last_valid_index()
        
        rows.append({
            "column": col,
            "total_rows": total,
            "present": n_present,
            "missing": n_missing,
            "pct_missing": pct_missing,
            "first_valid_date": first_valid.strftime("%Y-%m-%d") if first_valid is not None else "N/A",
            "last_valid_date": last_valid.strftime("%Y-%m-%d") if last_valid is not None else "N/A",
        })

    report_df = pd.DataFrame(rows)
    report_df.to_csv(report_path, index=False)
    
    print(f"\n✓ Missing value report saved to {report_path}")
    
    base_cols = [c for c in df.columns if "_lag" not in c and "_rmean" not in c 
                 and "_rstd" not in c and "_wchg" not in c and c != "YC_SLOPE_10Y2Y"]
    print("\n  Missing value summary (base series only):")
    for col in base_cols:
        n_missing = int(df[col].isna().sum())
        pct = round(100.0 * n_missing / len(df), 1)
        bar = "█" * max(0, int(pct / 5)) + "░" * max(0, 20 - int(pct / 5))
        print(f"    {col:25s}  {bar}  {pct:5.1f}% missing ({n_missing}/{len(df)})")

    if skipped:
        print(f"\n  Series not included (download failed): {', '.join(skipped)}")

    return report_path

def main():
    print("=" * 70)
    print("Financial Weather — Preprocessing Pipeline")
    print(f"Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    merged, missing_report, skipped = merge_all_series()

    featured, feature_descriptions = engineer_features(merged)

    save_processed_data(featured)
    save_data_dictionary(feature_descriptions)
    save_missing_value_report(featured, missing_report, skipped)

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETE")
    print(f"Final dataset: {featured.shape[0]} rows × {featured.shape[1]} columns")
    print(f"Date range: {featured.index.min().strftime('%Y-%m-%d')} to {featured.index.max().strftime('%Y-%m-%d')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
