import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.data_loader import load_raw_data


def check_data_quality(df: pd.DataFrame, name: str) -> None:
    print(f"\n{'='*60}")
    print(f"  DATA QUALITY REPORT: {name}")
    print(f"{'='*60}")
    print(f"  Shape          : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Date range     : {df.index[0].date()} → {df.index[-1].date()}")
    print(f"  Columns        : {list(df.columns)}")

    # --- Check 1: Missing values ---
    missing = df.isnull().sum()
    total_missing = missing.sum()
    if total_missing == 0:
        print(f"  Missing values : None")
    else:
        print(f"  Missing values :  Found {total_missing} NaN values")
        for col, count in missing.items():
            if count > 0:
                print(f"      {col}: {count} missing")

    # --- Check 2: Duplicate dates ---
    dupes = df.index.duplicated().sum()
    if dupes == 0:
        print(f"  Duplicate dates:  None")
    else:
        print(f"  Duplicate dates:  {dupes} duplicates found")

    # --- Check 3: Zero Close prices (impossible for NIFTY) ---
    if "Close" in df.columns:
        zeros = (df["Close"] == 0).sum()
        if zeros == 0:
            print(f"  Zero prices    :  None")
        else:
            print(f"  Zero prices    :  {zeros} zero Close values (bad data!)")

    # --- Check 4: Large date gaps (missing trading days) ---
    # Trading days should be ~1 day apart (Mon-Fri)
    # Gaps > 5 days = long weekend or market holiday cluster
    # Gaps > 10 days = something is wrong
    date_diffs = pd.Series(df.index).diff().dropna()
    large_gaps = date_diffs[date_diffs > pd.Timedelta(days=5)]
    if len(large_gaps) > 0:
        print(f"  Large gaps     :   {len(large_gaps)} gaps > 5 days")
        for idx, gap in large_gaps.items():
            gap_date = df.index[idx]
            print(f"      {gap_date.date()}: {gap.days} day gap")
    else:
        print(f"  Large gaps     :  No unusual gaps")

    print(f"{'='*60}")


def align_datasets(nifty_df: pd.DataFrame,
                   vix_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aligns NIFTY and VIX data to the same trading dates.

    THE PROBLEM:
    NIFTY has 1234 rows. VIX has 1224 rows.
    They don't share the exact same dates.
    We can only compute our index on dates where we have ALL data.

    THE SOLUTION — Inner Join:
    Keep only dates that exist in BOTH datasets.
    This is like a Venn diagram intersection.

    NIFTY dates:  [Jan 1, Jan 2, Jan 3, Jan 5, Jan 6]
    VIX dates:    [Jan 1, Jan 2,        Jan 5, Jan 6]
    Inner join:   [Jan 1, Jan 2,        Jan 5, Jan 6]  ← Jan 3 dropped

    Parameters:
        nifty_df : Raw NIFTY DataFrame
        vix_df   : Raw VIX DataFrame

    Returns:
        Single merged DataFrame with both datasets aligned
    """

    print("\n" + "="*60)
    print("  ALIGNING DATASETS")
    print("="*60)

    # Select only the columns we need
    # From NIFTY: Open, High, Low, Close, Volume (all needed)
    # From VIX: only Close (that's the VIX level we care about)
    nifty_clean = nifty_df[["Open", "High", "Low", "Close", "Volume"]].copy()
    vix_clean   = vix_df[["Close"]].copy()

    # Rename columns before merging to avoid confusion
    nifty_clean.columns = ["Nifty_Open", "Nifty_High",
                           "Nifty_Low",  "Nifty_Close", "Nifty_Volume"]
    vix_clean.columns   = ["VIX_Close"]

    print(f"  NIFTY rows before alignment : {len(nifty_clean)}")
    print(f"  VIX rows before alignment   : {len(vix_clean)}")

    # Inner join on the Date index
    # how="inner" = only keep dates present in BOTH DataFrames
    merged = pd.merge(
        nifty_clean,
        vix_clean,
        left_index  = True,
        right_index = True,
        how         = "inner"
    )

    rows_lost = len(nifty_clean) - len(merged)
    print(f"  Rows after alignment        : {len(merged)}")
    print(f"  Rows dropped (date mismatch): {rows_lost}")
    print(f"  Date range kept             : "
          f"{merged.index[0].date()} → {merged.index[-1].date()}")

    return merged


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Intelligently fills any remaining missing values.

    STRATEGY FOR FINANCIAL DATA:
    - Forward fill (ffill): Use the last known value
      This is correct for prices — if data is missing for a holiday,
      the "price" is the same as the previous close (market didn't move)
    - We only forward fill up to 2 consecutive days
      More than 2 consecutive NaNs = something is seriously wrong

    Parameters:
        df : Aligned DataFrame that may have some NaN values

    Returns:
        DataFrame with NaNs handled
    """

    nan_count_before = df.isnull().sum().sum()

    if nan_count_before == 0:
        print("\n   No missing values to handle")
        return df

    print(f"\n  Handling {nan_count_before} missing values...")

    # Forward fill — propagate last valid observation forward
    # limit=2 means: fill at most 2 consecutive NaN values
    # If there are 3+ consecutive NaNs, those remain NaN (we'll catch them)
    df = df.fillna(method="ffill", limit=2)

    nan_count_after = df.isnull().sum().sum()

    if nan_count_after > 0:
        print(f"      {nan_count_after} NaN values remain after forward fill")
        print(f"      These are likely at the very start of the data.")
        print(f"      Dropping those rows...")
        df = df.dropna()

    print(f"   Missing values resolved. Final rows: {len(df)}")
    return df


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds the most basic derived features to the aligned dataset.

    WHAT WE'RE ADDING:
    1. Daily Return — the % change in NIFTY from previous close
    2. Log Return   — log version of return (used in advanced quant finance)
    3. VIX Change   — daily change in VIX

    WHY LOG RETURNS?
    Simple return: (P_today - P_yesterday) / P_yesterday
    Log return:    ln(P_today / P_yesterday)

    Log returns are:
    - Additive over time (you can sum them over days)
    - Approximately normally distributed (good for statistics)
    - Standard in academic finance

    For this project we'll use simple returns for intuition,
    and log returns for ML features.
    """

    print("\n  Adding basic derived features...")

    # --- Daily Simple Return ---
    # pct_change() calculates (current - previous) / previous
    # First row will be NaN (no previous day to compare)
    df["Daily_Return"] = df["Nifty_Close"].pct_change()

    # --- Log Return ---
    # np.log(price_today / price_yesterday)
    df["Log_Return"] = np.log(df["Nifty_Close"] / df["Nifty_Close"].shift(1))

    # --- Rolling 20-day Return (momentum) ---
    # Sum of last 20 daily log returns = 20-day cumulative return
    df["Rolling_20d_Return"] = df["Log_Return"].rolling(
        window=config.RETURNS_WINDOW
    ).sum()

    # --- VIX Daily Change ---
    df["VIX_Change"] = df["VIX_Close"].pct_change()

    # Drop first row (NaN from pct_change)
    df = df.dropna(subset=["Daily_Return"])

    print(f"   Added: Daily_Return, Log_Return, Rolling_20d_Return, VIX_Change")
    return df


def process_and_save() -> pd.DataFrame:
    """
    Master function — runs the full data processing pipeline.

    PIPELINE ORDER:
    1. Load raw data
    2. Quality check each dataset
    3. Align on dates
    4. Handle missing values
    5. Add basic features
    6. Save to processed/

    Returns:
        Clean, aligned, feature-enriched DataFrame
    """

    print("\n" + "="*60)
    print("  FEAR & GREED INDEX — DATA PROCESSING PIPELINE")
    print("="*60)

    # Step 1 — Load raw data
    print("\n[Step 1] Loading raw data...")
    nifty_df = load_raw_data("nifty_raw.csv")
    vix_df   = load_raw_data("vix_raw.csv")

    if nifty_df.empty or vix_df.empty:
        print(" Cannot proceed — raw data missing. Run data_loader.py first.")
        return pd.DataFrame()

    # Step 2 — Quality check
    print("\n[Step 2] Running quality checks...")
    check_data_quality(nifty_df, "NIFTY 50")
    check_data_quality(vix_df,   "India VIX")

    # Step 3 — Align datasets
    print("\n[Step 3] Aligning datasets on common dates...")
    merged_df = align_datasets(nifty_df, vix_df)

    # Step 4 — Handle missing values
    print("\n[Step 4] Handling missing values...")
    clean_df = handle_missing_values(merged_df)

    # Step 5 — Add basic features
    print("\n[Step 5] Adding basic features...")
    featured_df = add_basic_features(clean_df)

    # Step 6 — Save
    print("\n[Step 6] Saving processed data...")
    save_path = os.path.join(config.PROCESSED_DIR, "market_data_processed.csv")
    featured_df.to_csv(save_path)
    print(f"  Saved to: {save_path}")
    print(f"  Final dataset: {len(featured_df)} rows × {len(featured_df.columns)} columns")
    print(f"\n  Columns in processed dataset:")
    for col in featured_df.columns:
        print(f"      → {col}")

    return featured_df


#Test
if __name__ == "__main__":
    df = process_and_save()

    if not df.empty:
        print("\n--- SAMPLE OUTPUT (last 5 rows) ---")
        pd.set_option("display.float_format", "{:.4f}".format)
        pd.set_option("display.max_columns", None)
        print(df.tail())

        print("\n--- BASIC STATISTICS ---")
        print(df[["Nifty_Close", "VIX_Close",
                  "Daily_Return", "Rolling_20d_Return"]].describe())