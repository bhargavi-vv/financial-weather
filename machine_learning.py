import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_PATH  = BASE_DIR / "data" / "processed" / "financial_weather_weekly.csv"
FIG_DIR    = BASE_DIR / "outputs" / "figures"
MODEL_DIR  = BASE_DIR / "outputs" / "model_metrics"
SHAP_DIR   = BASE_DIR / "outputs" / "shap_results"

for d in [FIG_DIR, MODEL_DIR, SHAP_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")
    return df


def create_targets(df):
    targets = {}
    for col in ["STLFSI4", "NFCI"]:
        if col in df.columns:
            targets[f"{col}_target_4w"] = df[col].shift(-4)
    return pd.DataFrame(targets, index=df.index)


def select_features(df):
    target_prefixes = ["STLFSI4", "NFCI", "ANFCI", "NFCICREDIT", "NFCIRISK",
                       "NFCILEVERAGE", "NFCINONFINLEVERAGE"]
    feature_cols = []
    for c in df.columns:
        if any(tag in c for tag in ["_lag", "_roll", "_change", "_std", "slope"]):
            feature_cols.append(c)
        elif not any(c.startswith(tp) for tp in target_prefixes):
            feature_cols.append(c)
    for c in df.columns:
        if c.startswith("NFCI") and c != "NFCI" and any(tag in c for tag in ["_lag", "_roll", "_change", "_std"]):
            if c not in feature_cols:
                feature_cols.append(c)
    return feature_cols


def chrono_split(df_feat, df_target, cutoff="2023-01-01"):
    mask_train = df_feat.index < cutoff
    mask_test  = df_feat.index >= cutoff
    return (
        df_feat[mask_train], df_feat[mask_test],
        df_target[mask_train], df_target[mask_test],
    )

def run_regression(df, target_col, label):
    print(f"\n{'='*70}")
    print(f"  REGRESSION — {label} ({target_col})")
    print(f"{'='*70}")

    targets = create_targets(df)
    feat_cols = select_features(df)
    combined = df[feat_cols].join(targets[[target_col]])
    
    start_date = "1994-01-01" if "STLFSI4" in target_col else "1971-01-01"
    combined = combined.loc[combined.index >= start_date].dropna(subset=[target_col])

    X = combined[feat_cols]
    y = combined[target_col]

    X_train, X_test, y_train, y_test = chrono_split(X, y)
    print(f"  Train: {len(X_train)} rows ({X_train.index.min().date()} to {X_train.index.max().date()}) | Test: {len(X_test)} rows ({X_test.index.min().date()} to {X_test.index.max().date()})")

    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    raw_col = target_col.replace("_target_4w", "")
    if raw_col in df.columns:
        baseline_pred = df.loc[X_test.index, raw_col]
        baseline_mae  = mean_absolute_error(y_test, baseline_pred)
        baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
    else:
        baseline_pred = y_test.shift(1).bfill()
        baseline_mae  = mean_absolute_error(y_test, baseline_pred)
        baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

    print(f"\n  XGBoost  — MAE: {mae:.4f}  RMSE: {rmse:.4f}")
    print(f"  Baseline — MAE: {baseline_mae:.4f}  RMSE: {baseline_rmse:.4f}")
    improvement_mae = (1 - mae / baseline_mae) * 100 if baseline_mae > 0 else 0
    print(f"  Improvement over baseline: {improvement_mae:.1f}% (MAE)")

    model_path = MODEL_DIR / f"xgb_regressor_{label}.joblib"
    joblib.dump(model, model_path)
    print(f"  Model saved → {model_path.name}")

    metrics = {
        "target": label,
        "task": "regression",
        "xgb_mae": mae,
        "xgb_rmse": rmse,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "improvement_mae_pct": improvement_mae,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    return model, metrics, X_test, y_test, feat_cols

def _classification_report(y_true, y_pred, y_prob, label, threshold_name):
    prec  = precision_score(y_true, y_pred, zero_division=0)
    rec   = recall_score(y_true, y_pred, zero_division=0)
    f1    = f1_score(y_true, y_pred, zero_division=0)

    try:
        roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc = float("nan")
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except ValueError:
        pr_auc = float("nan")

    return {
        "target": label,
        "threshold": threshold_name,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc,
        "pr_auc": pr_auc,
    }


def _save_curves(y_true, y_prob, label, threshold_name, model_name):
    tag = f"{label}_{threshold_name}_{model_name}"

    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax, name=model_name)
        ax.set_title(f"ROC — {label} ({threshold_name})")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"roc_{tag}.png", dpi=150)
    except Exception:
        pass
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax, name=model_name)
        ax.set_title(f"PR Curve — {label} ({threshold_name})")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"pr_{tag}.png", dpi=150)
    except Exception:
        pass
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    y_pred_binary = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Elevated"]).plot(ax=ax)
    ax.set_title(f"Confusion Matrix — {label} ({threshold_name}, {model_name})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"cm_{tag}.png", dpi=150)
    plt.close(fig)


def run_classification(df, target_col, label):
    print(f"\n{'='*70}")
    print(f"  CLASSIFICATION — {label} ({target_col})")
    print(f"{'='*70}")

    targets = create_targets(df)
    feat_cols = select_features(df)
    combined = df[feat_cols].join(targets[[target_col]])
    
    start_date = "1994-01-01" if "STLFSI4" in target_col else "1971-01-01"
    combined = combined.loc[combined.index >= start_date].dropna(subset=[target_col])

    X = combined[feat_cols]
    y_raw = combined[target_col]

    X_train, X_test, y_train_raw, y_test_raw = chrono_split(X, y_raw)

    all_metrics = []

    thresholds = {
        "zero_crossing": 0.0,
        "p75_high_stress": float(y_train_raw.quantile(0.75)),
    }
    print(f"  Thresholds: {thresholds}")
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    best_model = None
    for thr_name, thr_val in thresholds.items():
        y_train = (y_train_raw > thr_val).astype(int)
        y_test  = (y_test_raw  > thr_val).astype(int)

        pos_rate_train = y_train.mean()
        pos_rate_test  = y_test.mean()
        print(f"\n  --- {thr_name} (threshold={thr_val:.4f}) ---")
        print(f"  Positive rate — train: {pos_rate_train:.2%}, test: {pos_rate_test:.2%}")

        if y_train.nunique() < 2 or y_test.nunique() < 2:
            print(f"  ⚠ Only one class present — skipping {thr_name}")
            continue

        scale = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        xgb_clf = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=42,
            use_label_encoder=False,
            eval_metric="logloss",
            n_jobs=-1,
            verbosity=0,
        )
        xgb_clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        y_pred_xgb  = xgb_clf.predict(X_test)
        y_prob_xgb  = xgb_clf.predict_proba(X_test)[:, 1]

        m_xgb = _classification_report(y_test, y_pred_xgb, y_prob_xgb, label, thr_name)
        m_xgb["model"] = "XGBoost"
        all_metrics.append(m_xgb)

        print(f"  XGBoost   P:{m_xgb['precision']:.3f}  R:{m_xgb['recall']:.3f}  "
              f"F1:{m_xgb['f1']:.3f}  ROC:{m_xgb['roc_auc']:.3f}  PR:{m_xgb['pr_auc']:.3f}")

        _save_curves(y_test, y_prob_xgb, label, thr_name, "XGBoost")

        if thr_name == "zero_crossing":
            best_model = xgb_clf
            joblib.dump(xgb_clf, MODEL_DIR / f"xgb_classifier_{label}_zero.joblib")

        joblib.dump(xgb_clf, MODEL_DIR / f"xgb_classifier_{label}_{thr_name}.joblib")

        lr = LogisticRegression(
            max_iter=2000, solver="lbfgs", class_weight="balanced", random_state=42
        )
        impute_vals = X_train.median().fillna(0)
        X_train_lr = X_train.fillna(impute_vals)
        X_test_lr  = X_test.fillna(impute_vals)
        lr.fit(X_train_lr, y_train)
        y_pred_lr = lr.predict(X_test_lr)
        y_prob_lr = lr.predict_proba(X_test_lr)[:, 1]

        m_lr = _classification_report(y_test, y_pred_lr, y_prob_lr, label, thr_name)
        m_lr["model"] = "LogisticRegression"
        all_metrics.append(m_lr)

        print(f"  LogReg    P:{m_lr['precision']:.3f}  R:{m_lr['recall']:.3f}  "
              f"F1:{m_lr['f1']:.3f}  ROC:{m_lr['roc_auc']:.3f}  PR:{m_lr['pr_auc']:.3f}")

        _save_curves(y_test, y_prob_lr, label, thr_name, "LogReg")

    print(f"\n  RISK CONTEXT for {label}:")
    print("    • FALSE NEGATIVE (missing real stress): The model fails to warn")
    print("      of an approaching period of elevated financial stress. This is")
    print("      the costlier error in a risk-management setting — it means")
    print("      portfolios remain unhedged, liquidity buffers are not raised,")
    print("      and supervisors are not alerted. Financial losses can be severe.")
    print("    • FALSE POSITIVE (false alarm): The model predicts elevated stress")
    print("      that does not materialise. The cost is opportunity: hedges or")
    print("      de-risking actions reduce returns during what turns out to be a")
    print("      benign period. While costly, it is generally less damaging than")
    print("      an undetected stress episode.")

    y_test_zero = (y_test_raw > 0.0).astype(int)
    return best_model, all_metrics, X_test, y_test_zero, feat_cols

def main():
    print("Loading processed data …")
    df = load_data()
    print(f"  Shape: {df.shape}  |  Date range: {df.index.min()} → {df.index.max()}")

    reg_metrics = []
    reg_models = {}
    for col, label in [("STLFSI4_target_4w", "STLFSI4"), ("NFCI_target_4w", "NFCI")]:
        model, metrics, X_test, y_test, feat_cols = run_regression(df, col, label)
        reg_metrics.append(metrics)
        reg_models[label] = (model, X_test, y_test, feat_cols)

    reg_df = pd.DataFrame(reg_metrics)
    reg_df.to_csv(MODEL_DIR / "regression_metrics.csv", index=False)
    print("\n  Regression metrics saved → regression_metrics.csv")

    clf_metrics_all = []
    clf_models = {}
    for col, label in [("STLFSI4_target_4w", "STLFSI4"), ("NFCI_target_4w", "NFCI")]:
        model, metrics, X_test, y_test, feat_cols = run_classification(df, col, label)
        clf_metrics_all.extend(metrics)
        clf_models[label] = (model, X_test, y_test, feat_cols)

    clf_df = pd.DataFrame(clf_metrics_all)
    clf_df.to_csv(MODEL_DIR / "classification_metrics.csv", index=False)
    print("\n  Classification metrics saved → classification_metrics.csv")

    print("\n" + "=" * 70)
    print("  REGRESSION SUMMARY")
    print("=" * 70)
    print(reg_df.to_string(index=False))
    print("\n" + "=" * 70)
    print("  CLASSIFICATION SUMMARY")
    print("=" * 70)
    print(clf_df.to_string(index=False))

    return reg_models, clf_models


if __name__ == "__main__":
    main()
