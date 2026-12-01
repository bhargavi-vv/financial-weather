import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

warnings.filterwarnings('ignore', category=FutureWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'financial_weather_weekly.csv')
FIGURES_DIR = os.path.join(BASE_DIR, 'outputs', 'figures')
TABLES_DIR = os.path.join(BASE_DIR, 'outputs', 'tables')

sns.set_theme(style='whitegrid', font_scale=1.1)
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (14, 6),
})

TARGET_COLS = ['STLFSI4', 'NFCI', 'ANFCI']
PREDICTOR_CORE = [
    'BAMLH0A0HYM2', 'BAMLC0A4CBBB', 'VIXCLS',
    'DGS10', 'DGS2', 'T10Y2Y', 'DFF', 'WALCL', 'ICSA',
]
NICE_NAMES = {
    'STLFSI4': 'St. Louis Fed Financial Stress Index',
    'NFCI': 'Chicago Fed NFCI',
    'ANFCI': 'Adjusted NFCI',
    'NFCICREDIT': 'NFCI Credit Subindex',
    'NFCIRISK': 'NFCI Risk Subindex',
    'NFCILEVERAGE': 'NFCI Leverage Subindex',
    'NFCINONFINLEVERAGE': 'NFCI Non-Fin Leverage',
    'BAMLH0A0HYM2': 'HY Credit Spread (OAS)',
    'BAMLC0A4CBBB': 'BBB Corporate Spread',
    'VIXCLS': 'VIX',
    'DGS10': '10-Year Treasury Yield',
    'DGS2': '2-Year Treasury Yield',
    'T10Y2Y': '10Y-2Y Yield Spread',
    'DFF': 'Fed Funds Rate',
    'SOFR': 'SOFR',
    'WALCL': 'Fed Total Assets',
    'ICSA': 'Initial Jobless Claims',
    'UNRATE': 'Unemployment Rate',
    'CPIAUCSL': 'CPI (All Urban)',
    'DTWEXBGS': 'Trade-Weighted USD Index',
}


def _load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Processed data not found at {DATA_PATH}. "
            "Run data_collection.py and preprocessing.py first."
        )
    df = pd.read_csv(DATA_PATH, parse_dates=['date'])
    df.set_index('date', inplace=True)
    df.sort_index(inplace=True)
    print(f"[EDA] Loaded data: {df.shape[0]} rows × {df.shape[1]} columns "
          f"({df.index.min().date()} to {df.index.max().date()})")
    return df


def _ensure_dirs():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)


def _available(df: pd.DataFrame, cols: list) -> list:
    return [c for c in cols if c in df.columns]


def _nice(col: str) -> str:
    return NICE_NAMES.get(col, col)

def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_dirs()
    numeric = df.select_dtypes(include=[np.number])
    stats = numeric.agg(['count', 'mean', 'median', 'std', 'min', 'max']).T
    stats['missing_pct'] = (numeric.isna().sum() / len(numeric) * 100).round(2)
    stats.columns = ['count', 'mean', 'median', 'std', 'min', 'max', 'missing_pct']
    out = os.path.join(TABLES_DIR, 'summary_statistics.csv')
    stats.to_csv(out)
    print(f"\n{'='*70}")
    print("SUMMARY STATISTICS (first 20 variables)")
    print(f"{'='*70}")
    print(stats.head(20).to_string())
    print(f"\n[EDA] Saved summary statistics → {out}")
    return stats

def distribution_plots(df: pd.DataFrame) -> None:
    _ensure_dirs()
    key_vars = _available(df, TARGET_COLS + PREDICTOR_CORE)
    if not key_vars:
        print("[EDA] No key variables found for distribution plots.")
        return

    for col in key_vars:
        series = df[col].dropna()
        if series.empty:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Histogram
        axes[0].hist(series, bins=50, color='steelblue', edgecolor='white', alpha=0.85)
        axes[0].set_title(f'{_nice(col)} — Distribution')
        axes[0].set_xlabel(col)
        axes[0].set_ylabel('Frequency')
        axes[0].axvline(series.mean(), color='red', ls='--', lw=1.2, label=f'Mean={series.mean():.3f}')
        axes[0].axvline(series.median(), color='orange', ls='--', lw=1.2, label=f'Median={series.median():.3f}')
        axes[0].legend()

        # Boxplot
        axes[1].boxplot(series, vert=True, widths=0.5,
                        patch_artist=True,
                        boxprops=dict(facecolor='lightblue', color='steelblue'),
                        medianprops=dict(color='red', lw=2))
        axes[1].set_title(f'{_nice(col)} — Box Plot')
        axes[1].set_ylabel(col)

        fig.tight_layout()
        path = os.path.join(FIGURES_DIR, f'distribution_{col}.png')
        fig.savefig(path)
        plt.close(fig)

    print(f"[EDA] Saved distribution plots for {len(key_vars)} variables → {FIGURES_DIR}")

def time_series_plots(df: pd.DataFrame) -> None:
    _ensure_dirs()

    groups = {
        'stress_indices': {
            'title': 'Financial Stress Indices',
            'cols': _available(df, ['STLFSI4', 'NFCI', 'ANFCI']),
        },
        'credit_spreads': {
            'title': 'Credit Spreads (OAS)',
            'cols': _available(df, ['BAMLH0A0HYM2', 'BAMLC0A4CBBB']),
        },
        'treasury_yields': {
            'title': 'Treasury Yields & Spread',
            'cols': _available(df, ['DGS10', 'DGS2', 'T10Y2Y']),
        },
        'vix': {
            'title': 'VIX — CBOE Volatility Index',
            'cols': _available(df, ['VIXCLS']),
        },
        'fed_policy': {
            'title': 'Fed Policy Variables',
            'cols': _available(df, ['DFF', 'WALCL']),
        },
    }

    for key, grp in groups.items():
        cols = grp['cols']
        if not cols:
            continue
        fig, ax = plt.subplots(figsize=(16, 5))
        for c in cols:
            ax.plot(df.index, df[c], label=_nice(c), lw=1.0)
        ax.set_title(grp['title'])
        ax.set_xlabel('Date')
        ax.legend(loc='best')
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        fig.autofmt_xdate()
        fig.tight_layout()
        path = os.path.join(FIGURES_DIR, f'timeseries_{key}.png')
        fig.savefig(path)
        plt.close(fig)

    print(f"[EDA] Saved time-series plots → {FIGURES_DIR}")

def correlation_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_dirs()
    cols = _available(df, TARGET_COLS + PREDICTOR_CORE)
    if len(cols) < 2:
        print("[EDA] Not enough variables for correlation heatmap.")
        return pd.DataFrame()

    corr = df[cols].corr(method='pearson')

    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    cmap = sns.diverging_palette(240, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, vmin=-1, vmax=1,
                annot=True, fmt='.2f', linewidths=0.5,
                xticklabels=[_nice(c) for c in cols],
                yticklabels=[_nice(c) for c in cols],
                ax=ax)
    ax.set_title('Pearson Correlation Matrix — Core Variables')
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, 'correlation_heatmap.png')
    fig.savefig(path)
    plt.close(fig)

    out = os.path.join(TABLES_DIR, 'correlation_matrix.csv')
    corr.to_csv(out)
    print(f"[EDA] Saved correlation heatmap → {path}")
    print(f"[EDA] Saved correlation matrix  → {out}")

    print("\n--- Top absolute correlations (|r| ≥ 0.7, off-diagonal) ---")
    upper = corr.where(~np.triu(np.ones_like(corr, dtype=bool)))
    pairs = upper.stack().reset_index()
    pairs.columns = ['var1', 'var2', 'r']
    pairs['abs_r'] = pairs['r'].abs()
    notable = pairs[pairs['abs_r'] >= 0.7].sort_values('abs_r', ascending=False)
    if notable.empty:
        print("  No pair exceeds |r| = 0.7.")
    else:
        for _, row in notable.iterrows():
            print(f"  {row['var1']:25s} ↔ {row['var2']:25s}  r = {row['r']:+.3f}")

    return corr

def rolling_statistics(df: pd.DataFrame) -> None:
    _ensure_dirs()
    targets = _available(df, ['STLFSI4', 'NFCI', 'VIXCLS'])
    if not targets:
        print("[EDA] No target variables available for rolling statistics.")
        return

    for col in targets:
        series = df[col].dropna()
        if len(series) < 12:
            continue

        roll_mean = series.rolling(12).mean()
        roll_std = series.rolling(12).std()

        fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)

        axes[0].plot(series.index, series, alpha=0.35, label='Raw', color='grey')
        axes[0].plot(roll_mean.index, roll_mean, label='12-wk Rolling Mean',
                     color='steelblue', lw=1.8)
        axes[0].set_title(f'{_nice(col)} — 12-Week Rolling Mean')
        axes[0].set_ylabel(col)
        axes[0].legend()

        axes[1].plot(roll_std.index, roll_std, color='darkorange', lw=1.5,
                     label='12-wk Rolling Std')
        axes[1].set_title(f'{_nice(col)} — 12-Week Rolling Std Dev')
        axes[1].set_ylabel('Std Dev')
        axes[1].set_xlabel('Date')
        axes[1].legend()

        for a in axes:
            a.xaxis.set_major_locator(mdates.YearLocator(2))
            a.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        fig.autofmt_xdate()
        fig.tight_layout()
        path = os.path.join(FIGURES_DIR, f'rolling_stats_{col}.png')
        fig.savefig(path)
        plt.close(fig)

    print(f"[EDA] Saved rolling-statistics plots → {FIGURES_DIR}")

def crisis_analysis(df: pd.DataFrame) -> None:
    _ensure_dirs()

    crises = {
        'gfc_2008': {
            'label': '2008 Global Financial Crisis',
            'start': '2008-09-01',
            'end': '2009-03-31',
            'narrative': (
                "The GFC saw the most extreme readings in both STLFSI4 and NFCI "
                "on record. Credit spreads exploded as Lehman Brothers collapsed "
                "(Sep 15 2008), and the VIX reached all-time highs near 80. "
                "Stress indices peaked in late 2008 / early 2009, reflecting "
                "widespread bank insolvency fears and a total credit-market freeze."
            ),
        },
        'covid_2020': {
            'label': 'COVID-19 Pandemic Shock',
            'start': '2020-02-01',
            'end': '2020-06-30',
            'narrative': (
                "COVID-19 triggered the fastest VIX spike in history (peaking "
                "near 82 in March 2020) and an abrupt widening of credit spreads. "
                "Unlike the GFC, the stress was sharp but brief — massive Fed "
                "intervention (unlimited QE, credit facilities) compressed "
                "spreads rapidly. STLFSI4 and NFCI rose sharply but fell back "
                "much faster than in 2008, showing a V-shaped stress episode."
            ),
        },
        'banking_2023': {
            'label': '2023 Banking Turmoil (SVB / Signature / First Republic)',
            'start': '2023-03-01',
            'end': '2023-05-31',
            'narrative': (
                "The failure of Silicon Valley Bank (Mar 10), Signature Bank, "
                "and later First Republic caused a moderate stress spike — "
                "mostly in bank-related credit spreads and the NFCI. "
                "The VIX rose only modestly (~26), and the stress was largely "
                "contained to the banking sector. STLFSI4 showed a milder "
                "reaction than NFCI, reflecting the narrower scope of contagion "
                "compared with 2008 or COVID."
            ),
        },
    }

    plot_cols_left = _available(df, ['STLFSI4', 'NFCI'])
    plot_cols_right = _available(df, ['VIXCLS', 'BAMLH0A0HYM2'])

    if not plot_cols_left and not plot_cols_right:
        print("[EDA] Insufficient variables for crisis analysis.")
        return

    for key, info in crises.items():
        sub = df.loc[info['start']:info['end']]
        if sub.empty:
            print(f"[EDA] No data for crisis period: {info['label']}")
            continue

        fig, ax1 = plt.subplots(figsize=(14, 6))
        colors_left = ['#1f77b4', '#ff7f0e']
        colors_right = ['#2ca02c', '#d62728']

        for i, c in enumerate(plot_cols_left):
            if c in sub.columns:
                ax1.plot(sub.index, sub[c], label=_nice(c),
                         color=colors_left[i % len(colors_left)], lw=1.8)
        ax1.set_ylabel('Stress Index Level', color='#1f77b4')
        ax1.tick_params(axis='y', labelcolor='#1f77b4')

        if plot_cols_right:
            ax2 = ax1.twinx()
            for i, c in enumerate(plot_cols_right):
                if c in sub.columns:
                    ax2.plot(sub.index, sub[c], label=_nice(c),
                             color=colors_right[i % len(colors_right)],
                             lw=1.8, ls='--')
            ax2.set_ylabel('VIX / HY Spread', color='#2ca02c')
            ax2.tick_params(axis='y', labelcolor='#2ca02c')
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        else:
            ax1.legend(loc='upper left')

        ax1.set_title(info['label'])
        ax1.set_xlabel('Date')
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        fig.autofmt_xdate()
        fig.tight_layout()
        path = os.path.join(FIGURES_DIR, f'crisis_{key}.png')
        fig.savefig(path)
        plt.close(fig)

        print(f"\n{'─'*70}")
        print(f"  {info['label']}")
        print(f"{'─'*70}")
        print(f"  {info['narrative']}")

        for c in plot_cols_left + plot_cols_right:
            if c in sub.columns:
                s = sub[c].dropna()
                if not s.empty:
                    peak_val = s.max()
                    peak_date = s.idxmax().strftime('%Y-%m-%d')
                    print(f"    {_nice(c):40s}  peak = {peak_val:>10.3f}  on {peak_date}")

    print(f"\n[EDA] Saved crisis-analysis plots → {FIGURES_DIR}")

def stress_comparison(df: pd.DataFrame) -> None:
    _ensure_dirs()
    if 'STLFSI4' not in df.columns or 'NFCI' not in df.columns:
        print("[EDA] STLFSI4 or NFCI not available for stress comparison.")
        return

    pair = df[['STLFSI4', 'NFCI']].dropna()
    if pair.empty:
        print("[EDA] No overlapping observations for STLFSI4 and NFCI.")
        return

    pearson_r = pair['STLFSI4'].corr(pair['NFCI'])
    spearman_r = pair['STLFSI4'].corr(pair['NFCI'], method='spearman')

    sign_agree = ((pair['STLFSI4'] > 0) == (pair['NFCI'] > 0)).mean() * 100

    fig, ax1 = plt.subplots(figsize=(16, 5))
    ax1.plot(pair.index, pair['STLFSI4'], label='STLFSI4', color='steelblue', lw=1.2)
    ax1.set_ylabel('STLFSI4', color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax2 = ax1.twinx()
    ax2.plot(pair.index, pair['NFCI'], label='NFCI', color='darkorange', lw=1.2)
    ax2.set_ylabel('NFCI', color='darkorange')
    ax2.tick_params(axis='y', labelcolor='darkorange')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    ax1.set_title('STLFSI4 vs NFCI Over Time')
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'stress_comparison_timeseries.png'))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(pair['STLFSI4'], pair['NFCI'], alpha=0.3, s=12, color='steelblue')
    z = np.polyfit(pair['STLFSI4'], pair['NFCI'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(pair['STLFSI4'].min(), pair['STLFSI4'].max(), 200)
    ax.plot(x_line, p(x_line), color='red', lw=1.5,
            label=f'OLS: NFCI = {z[0]:.3f}·STLFSI4 + {z[1]:.3f}')
    ax.set_xlabel('STLFSI4')
    ax.set_ylabel('NFCI')
    ax.set_title('STLFSI4 vs NFCI — Scatter Plot')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'stress_comparison_scatter.png'))
    plt.close(fig)

    print(f"\n{'='*70}")
    print("STRESS INDEX COMPARISON — STLFSI4 vs NFCI")
    print(f"{'='*70}")
    print(f"  Overlapping observations : {len(pair)}")
    print(f"  Pearson correlation      : {pearson_r:+.4f}")
    print(f"  Spearman correlation     : {spearman_r:+.4f}")
    print(f"  Sign agreement           : {sign_agree:.1f}%")
    print(f"  OLS slope (NFCI on STLFSI4): {z[0]:.4f}")
    print()
    if pearson_r > 0.8:
        print("  → The two indices are highly correlated and largely agree on stress episodes.")
    elif pearson_r > 0.5:
        print("  → Moderate positive correlation; the indices capture related but distinct aspects of financial conditions.")
    else:
        print("  → Weak correlation; the indices measure quite different facets of financial stress.")
    print(f"\n[EDA] Saved stress-comparison plots → {FIGURES_DIR}")

def run_eda() -> None:
    """Execute all EDA functions in sequence."""
    print("\n" + "█" * 70)
    print("  EXPLORATORY DATA ANALYSIS — Financial Weather Project")
    print("█" * 70 + "\n")

    df = _load_data()

    print("\n[1/7] Summary Statistics ...")
    summary_statistics(df)

    print("\n[2/7] Distribution Plots ...")
    distribution_plots(df)

    print("\n[3/7] Time-Series Plots ...")
    time_series_plots(df)

    print("\n[4/7] Correlation Heatmap ...")
    correlation_heatmap(df)

    print("\n[5/7] Rolling Statistics ...")
    rolling_statistics(df)

    print("\n[6/7] Crisis Analysis ...")
    crisis_analysis(df)

    print("\n[7/7] Stress Index Comparison ...")
    stress_comparison(df)

    print("\n" + "█" * 70)
    print("  EDA COMPLETE")
    print("█" * 70 + "\n")


if __name__ == '__main__':
    run_eda()
