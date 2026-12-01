import os
import sys
import time
import urllib.request
import urllib.error
import csv
from datetime import datetime, date

import pandas as pd
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")
METADATA_DIR = os.path.join(PROJECT_DIR, "data", "metadata")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

FRED_CSV_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"

SERIES = [
    ("STLFSI4",           "St. Louis Fed Financial Stress Index",       "Weekly",  "Index",          "target"),
    ("NFCI",              "Chicago Fed National Financial Conditions Index", "Weekly", "Index",      "target"),
    ("ANFCI",             "Adjusted NFCI",                              "Weekly",  "Index",          "target"),
    ("NFCICREDIT",        "NFCI Credit Subindex",                       "Weekly",  "Index",          "target"),
    ("NFCIRISK",          "NFCI Risk Subindex",                         "Weekly",  "Index",          "target"),
    ("NFCILEVERAGE",      "NFCI Leverage Subindex",                     "Weekly",  "Index",          "target"),
    ("NFCINONFINLEVERAGE","NFCI Nonfinancial Leverage Subindex",        "Weekly",  "Index",          "target"),

    ("BAMLH0A0HYM2",     "ICE BofA US High Yield Option-Adjusted Spread", "Daily", "Percent",       "predictor"),
    ("BAMLC0A4CBBB",     "ICE BofA BBB US Corporate Index OAS",        "Daily",   "Percent",        "predictor"),
    ("VIXCLS",           "CBOE Volatility Index (VIX)",                 "Daily",   "Index",          "predictor"),
    ("DGS10",            "10-Year Treasury Constant Maturity Rate",     "Daily",   "Percent",        "predictor"),
    ("DGS2",             "2-Year Treasury Constant Maturity Rate",      "Daily",   "Percent",        "predictor"),
    ("T10Y2Y",           "10-Year Treasury Minus 2-Year Treasury",      "Daily",   "Percent",        "predictor"),
    ("DFF",              "Effective Federal Funds Rate",                 "Daily",   "Percent",        "predictor"),
    ("SOFR",             "Secured Overnight Financing Rate",            "Daily",   "Percent",        "predictor"),
    ("WALCL",            "Federal Reserve Total Assets",                "Weekly",  "Millions of USD", "predictor"),
    ("ICSA",             "Initial Jobless Claims",                      "Weekly",  "Number",         "predictor"),
    ("UNRATE",           "Unemployment Rate",                           "Monthly", "Percent",        "predictor"),
    ("CPIAUCSL",         "Consumer Price Index for All Urban Consumers","Monthly", "Index 1982-84=100","predictor"),
    ("DTWEXBGS",         "Trade Weighted U.S. Dollar Index: Broad, Goods and Services", "Daily", "Index Jan 2006=100", "predictor"),
]


def ensure_dirs():
    for d in [RAW_DIR, METADATA_DIR, DATA_DIR]:
        os.makedirs(d, exist_ok=True)


def download_series(series_id, retries=3, delay=2.0):
    url = f"{FRED_CSV_BASE}?id={series_id}"
    filepath = os.path.join(RAW_DIR, f"{series_id}.csv")

    for attempt in range(1, retries + 1):
        try:
            print(f"  [{attempt}/{retries}] Downloading {series_id} from {url} ...")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (FinancialWeather DataCollector)"}
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                raw_bytes = response.read()

            text = raw_bytes.decode("utf-8", errors="replace")
            lines = text.strip().splitlines()
            if len(lines) < 2:
                raise ValueError(f"Response too short ({len(lines)} lines) — might not be valid data.")

            header = lines[0].strip()
            if "DATE" not in header.upper():
                raise ValueError(f"Unexpected header: {header}")

            with open(filepath, "w", encoding="utf-8", newline="") as f:
                f.write(text)

            print(f"  ✓ {series_id}: saved {len(lines)-1} rows to {filepath}")
            return (True, filepath)

        except Exception as e:
            print(f"  ✗ Attempt {attempt} failed for {series_id}: {e}")
            if attempt < retries:
                wait = delay * (2 ** (attempt - 1))
                print(f"    Retrying in {wait:.1f}s ...")
                time.sleep(wait)

    return (False, f"All {retries} attempts failed for {series_id}")


def analyze_raw_csv(filepath, series_id):
    try:
        df = pd.read_csv(filepath, dtype=str)
        date_cols = [c for c in df.columns if c.strip().lower() in ["date", "observation_date"]]
        date_col = date_cols[0] if date_cols else df.columns[0]
        val_cols = [c for c in df.columns if c != date_col]
        val_col = val_cols[0] if val_cols else df.columns[1]

        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

        n_missing = int((df[val_col] == ".").sum() + df[val_col].isna().sum())
        n_obs = len(df)
        start_date = df[date_col].min()
        end_date = df[date_col].max()

        return {
            "start_date": start_date.strftime("%Y-%m-%d") if pd.notna(start_date) else "N/A",
            "end_date": end_date.strftime("%Y-%m-%d") if pd.notna(end_date) else "N/A",
            "n_obs": n_obs,
            "n_missing": n_missing,
        }
    except Exception as e:
        print(f"  Warning: could not analyze {filepath}: {e}")
        return {"start_date": "N/A", "end_date": "N/A", "n_obs": 0, "n_missing": 0}


def create_inventory(results):
    inventory_path = os.path.join(DATA_DIR, "dataset_inventory.csv")
    fieldnames = [
        "series_id", "name", "source", "download_url", "frequency",
        "units", "start_date", "end_date", "n_obs", "n_missing", "purpose", "status"
    ]
    with open(inventory_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print(f"\n✓ Inventory saved to {inventory_path}")


def create_metadata_doc(results):
    md_path = os.path.join(METADATA_DIR, "dataset_sources.md")
    lines = [
        "# Financial Weather — Dataset Sources & Citations",
        "",
        "All data sourced from the **Federal Reserve Economic Data (FRED)** maintained by",
        "the Federal Reserve Bank of St. Louis.",
        "",
        f"**Data downloaded on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Citation",
        "",
        "> Federal Reserve Bank of St. Louis, FRED Economic Data.",
        "> https://fred.stlouisfed.org/",
        "",
        "## Series Details",
        "",
        "| Series ID | Name | Frequency | Units | FRED URL |",
        "|-----------|------|-----------|-------|----------|",
    ]

    for r in results:
        fred_url = f"https://fred.stlouisfed.org/series/{r['series_id']}"
        lines.append(
            f"| {r['series_id']} | {r['name']} | {r['frequency']} | {r['units']} | [{fred_url}]({fred_url}) |"
        )

    lines += [
        "",
        "## Target Variables",
        "",
        "These financial stress and conditions indices are the quantities we aim to forecast:",
        "",
    ]

    for r in results:
        if r["purpose"] == "target":
            lines.append(f"- **{r['series_id']}** — {r['name']}")

    lines += [
        "",
        "## Predictor Variables",
        "",
        "Market and macroeconomic indicators used as features:",
        "",
    ]

    for r in results:
        if r["purpose"] == "predictor":
            lines.append(f"- **{r['series_id']}** — {r['name']} ({r['frequency']})")

    lines += [
        "",
        "## Data License & Terms",
        "",
        "FRED data is generally available for research and educational use.",
        "See [FRED Terms of Use](https://fred.stlouisfed.org/legal/) for details.",
        "",
        "Individual series may carry additional restrictions from their original sources",
        "(e.g., ICE/BofA indices, CBOE VIX).",
        "",
    ]

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"✓ Metadata documentation saved to {md_path}")


def main():
    """Main entry point: download all series, build inventory, create metadata."""
    print("=" * 70)
    print("Financial Weather — Data Collection")
    print(f"Downloading {len(SERIES)} FRED series")
    print(f"Output directory: {RAW_DIR}")
    print("=" * 70)

    ensure_dirs()

    results = []
    successes = 0
    failures = 0

    for series_id, name, frequency, units, purpose in SERIES:
        print(f"\n--- {series_id}: {name} ---")
        ok, path_or_error = download_series(series_id)

        download_url = f"{FRED_CSV_BASE}?id={series_id}"

        if ok:
            stats = analyze_raw_csv(path_or_error, series_id)
            results.append({
                "series_id": series_id,
                "name": name,
                "source": "FRED",
                "download_url": download_url,
                "frequency": frequency,
                "units": units,
                "start_date": stats["start_date"],
                "end_date": stats["end_date"],
                "n_obs": stats["n_obs"],
                "n_missing": stats["n_missing"],
                "purpose": purpose,
                "status": "ok",
            })
            successes += 1
        else:
            results.append({
                "series_id": series_id,
                "name": name,
                "source": "FRED",
                "download_url": download_url,
                "frequency": frequency,
                "units": units,
                "start_date": "N/A",
                "end_date": "N/A",
                "n_obs": 0,
                "n_missing": 0,
                "purpose": purpose,
                "status": f"FAILED: {path_or_error}",
            })
            failures += 1

        time.sleep(0.5)

    create_inventory(results)
    create_metadata_doc(results)

    print("\n" + "=" * 70)
    print(f"DOWNLOAD SUMMARY: {successes} succeeded, {failures} failed out of {len(SERIES)}")
    print("=" * 70)

    if failures > 0:
        print("\nFailed series:")
        for r in results:
            if r["status"].startswith("FAILED"):
                print(f"  ✗ {r['series_id']}: {r['status']}")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
