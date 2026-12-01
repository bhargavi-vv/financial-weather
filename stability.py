import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAP_DIR = os.path.join(BASE_DIR, "outputs", "shap_results")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
TABLES_DIR = os.path.join(BASE_DIR, "outputs", "tables")

for d in [FIGURES_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({"font.size": 10, "savefig.dpi": 200, "savefig.bbox": "tight"})


def run_attribution_stability(target_name="STLFSI4"):
    print(f"\n{'='*70}")
    print(f"ATTRIBUTION STABILITY ANALYSIS: {target_name}")
    print(f"{'='*70}")

    channel_csv = os.path.join(SHAP_DIR, f"driver_group_contributions_{target_name.lower()}.csv")
    shap_csv = os.path.join(SHAP_DIR, f"shap_values_{target_name.lower()}.csv")

    if not os.path.exists(channel_csv) or not os.path.exists(shap_csv):
        raise FileNotFoundError("SHAP outputs missing. Run explainability.py first.")

    channel_df = pd.read_csv(channel_csv, index_col=0, parse_dates=True)
    shap_df = pd.read_csv(shap_csv, index_col=0, parse_dates=True)

    core_channels = ["Credit_Spreads", "Funding_Liquidity", "Equity_Volatility", "Rates_Safe_Asset"]
    avail_channels = [c for c in core_channels if c in channel_df.columns]

    leading_drivers = []
    leading_shares = []
    persistence_counter = 0
    prev_driver = None
    persistence_weeks = []
    rank_correlations = [1.0]
    top5_overlaps = [1.0]

    for t in range(len(channel_df)):
        row = channel_df[avail_channels].iloc[t]
        top_driver = row.idxmax()
        top_share = row.max()
        leading_drivers.append(top_driver)
        leading_shares.append(round(top_share, 2))

        if top_driver == prev_driver:
            persistence_counter += 1
        else:
            persistence_counter = 1
            prev_driver = top_driver
        persistence_weeks.append(persistence_counter)

        if t > 0:
            prev_row = channel_df[avail_channels].iloc[t - 1]
            rho, _ = spearmanr(row.values, prev_row.values)
            rank_correlations.append(round(rho, 3) if not np.isnan(rho) else 1.0)

            top5_curr = set(shap_df.iloc[t].abs().nlargest(5).index)
            top5_prev = set(shap_df.iloc[t - 1].abs().nlargest(5).index)
            overlap = len(top5_curr.intersection(top5_prev)) / 5.0
            top5_overlaps.append(round(overlap, 2))

    stability_df = pd.DataFrame({
        "Date": channel_df.index,
        "Leading_Driver": leading_drivers,
        "Leading_Driver_Share_Pct": leading_shares,
        "Persistence_Weeks": persistence_weeks,
        "Week_over_Week_Rank_Corr": rank_correlations,
        "Top5_Feature_Overlap": top5_overlaps
    }).set_index("Date")

    stability_score = (
        np.clip(stability_df["Persistence_Weeks"] / 4.0, 0, 1) * 40.0 +
        ((stability_df["Week_over_Week_Rank_Corr"] + 1) / 2.0) * 30.0 +
        stability_df["Top5_Feature_Overlap"] * 30.0
    ).round(1)
    stability_df["Attribution_Stability_Score"] = stability_score

    table_path = os.path.join(TABLES_DIR, f"attribution_stability_{target_name.lower()}.csv")
    stability_df.to_csv(table_path)
    print(f"Saved attribution stability metrics to {table_path}")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    color_map = {
        "Credit_Spreads": "#d95f02",
        "Funding_Liquidity": "#7570b3",
        "Equity_Volatility": "#e7298a",
        "Rates_Safe_Asset": "#1b9e77"
    }
    driver_codes = [list(color_map.keys()).index(d) if d in color_map else 0 for d in leading_drivers]
    
    scatter = axes[0].scatter(
        stability_df.index,
        leading_shares,
        c=[color_map.get(d, "gray") for d in leading_drivers],
        s=45,
        alpha=0.85
    )
    axes[0].set_ylabel("Leading Driver Share (%)")
    axes[0].set_title(f"{target_name}: Leading Driver Channel & Share of Total Stress Attribution")
    
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8, label=k.replace("_", " ")) 
               for k, c in color_map.items()]
    axes[0].legend(handles=handles, loc="upper right")

    axes[1].plot(stability_df.index, stability_df["Persistence_Weeks"], color="navy", lw=1.8, label="Consecutive Weeks as Leading Driver")
    axes[1].axhline(3, color="red", linestyle="--", label="Persistence Threshold (3 Weeks)")
    axes[1].set_ylabel("Persistence (Weeks)")
    axes[1].set_xlabel("Date")
    axes[1].set_title(f"{target_name}: Driver Attribution Persistence Over Time")
    axes[1].legend(loc="upper left")

    plt.tight_layout()
    fig1_path = os.path.join(FIGURES_DIR, f"leading_driver_timeline_{target_name.lower()}.png")
    plt.savefig(fig1_path)
    plt.close()
    print(f"Saved leading driver timeline to {fig1_path}")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(stability_df.index, stability_df["Attribution_Stability_Score"], color="darkgreen", lw=1.8, label="Attribution Stability Score (0-100)")
    ax.plot(stability_df.index, stability_df["Top5_Feature_Overlap"] * 100, color="orange", linestyle=":", label="Top-5 Feature Overlap (%)")
    ax.axhline(70, color="gray", linestyle="--", alpha=0.7, label="High Stability Threshold (70)")
    ax.set_ylabel("Score / Percentage")
    ax.set_xlabel("Date")
    ax.set_title(f"{target_name}: Explanation Stability & Feature Overlap Consistency")
    ax.legend(loc="lower left")
    plt.tight_layout()
    fig2_path = os.path.join(FIGURES_DIR, f"stability_score_{target_name.lower()}.png")
    plt.savefig(fig2_path)
    plt.close()
    print(f"Saved stability score figure to {fig2_path}")

    avg_score = stability_df["Attribution_Stability_Score"].mean()
    persistent_weeks_pct = (stability_df["Persistence_Weeks"] >= 3).mean() * 100
    print(f"\nAttribution Stability Summary ({target_name}):")
    print(f"  Average Attribution Stability Score: {avg_score:.1f} / 100")
    print(f"  Weeks with >= 3 weeks persistence: {persistent_weeks_pct:.1f}%")
    print(f"  Average top-5 feature overlap: {stability_df['Top5_Feature_Overlap'].mean() * 100:.1f}%")
    return stability_df


def main():
    print("=" * 70)
    print("FINANCIAL WEATHER: ATTRIBUTION STABILITY PIPELINE")
    print("=" * 70)
    for target in ["STLFSI4", "NFCI"]:
        try:
            run_attribution_stability(target)
        except Exception as e:
            print(f"Error running stability for {target}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print("ATTRIBUTION STABILITY COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

