import requests
import pandas as pd
import numpy as np
import os, sys, time, zipfile
from datetime import datetime, timedelta
from io import BytesIO, StringIO

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# BHAVCOPY DOWNLOADERS — Two format attempts per date

def _try_new_format(date: datetime) -> pd.DataFrame:
    """
    Tries the NEW UDiFF zip format (July 2024 onwards).
    URL: BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip
    """
    date_str = date.strftime("%Y%m%d")
    url = (
        f"https://nsearchives.nseindia.com/content/fo/"
        f"BhavCopy_NSE_FO_0_0_0_{date_str}_F_0000.csv.zip"
    )

    try:
        r = requests.get(url, headers=config.HEADERS, timeout=15)
        if r.status_code != 200:
            return pd.DataFrame()

        # It's a zip — extract the CSV inside
        with zipfile.ZipFile(BytesIO(r.content)) as z:
            # Get the first CSV file inside the zip
            csv_files = [f for f in z.namelist() if f.endswith(".csv")]
            if not csv_files:
                return pd.DataFrame()
            with z.open(csv_files[0]) as f:
                df = pd.read_csv(f)
        return df

    except Exception:
        return pd.DataFrame()


def _try_old_format(date: datetime) -> pd.DataFrame:
    """
    Tries the OLD plain CSV format (before July 2024).
    URL: BhavCopy_FOO_YYYYMMDD_F.csv
    """
    date_str = date.strftime("%Y%m%d")
    url = (
        f"https://nsearchives.nseindia.com/content/fo/"
        f"BhavCopy_FOO_{date_str}_F.csv"
    )

    try:
        r = requests.get(url, headers=config.HEADERS, timeout=15)
        if r.status_code != 200:
            return pd.DataFrame()
        df = pd.read_csv(StringIO(r.text))
        return df

    except Exception:
        return pd.DataFrame()


def _extract_pcr(df: pd.DataFrame) -> float:
    """
    Extracts NIFTY PCR from a Bhavcopy DataFrame.
    Handles both old and new column name formats.

    NEW UDiFF columns: FinInstrmTp, TckrSymb, OptnTp, OpnIntrst
    OLD columns:       INSTRUMENT,  SYMBOL,   OPTION_TYPE, OPEN_INT
    """
    if df.empty:
        return None

    try:
        df.columns = df.columns.str.strip()

        # --- Detect format by checking column names ---
        if "TckrSymb" in df.columns:
            # NEW UDiFF format
            mask = (
                (df["TckrSymb"] == "NIFTY") &
                (df["FinInstrmTp"] == "IO")   # IO = Index Options
            )
            nifty = df[mask].copy()
            opt_col = "OptnTp"
            oi_col  = "OpnIntrst"

        elif "SYMBOL" in df.columns:
            # OLD format
            mask = (
                (df["SYMBOL"] == "NIFTY") &
                (df["INSTRUMENT"] == "OPTIDX")
            )
            nifty = df[mask].copy()

            # Find option type column
            opt_col = next(
                (c for c in ["OPTION_TYPE", "OPTIONTYPE"]
                 if c in df.columns), None
            )
            oi_col = next(
                (c for c in ["OPEN_INT", "OPENINTEREST", "OI"]
                 if c in df.columns), None
            )

        else:
            return None

        if nifty.empty or opt_col is None or oi_col is None:
            return None

        # Convert OI to numeric (sometimes stored as string with commas)
        nifty[oi_col] = pd.to_numeric(
            nifty[oi_col].astype(str).str.replace(",", ""),
            errors="coerce"
        ).fillna(0)

        call_oi = nifty[nifty[opt_col] == "CE"][oi_col].sum()
        put_oi  = nifty[nifty[opt_col] == "PE"][oi_col].sum()

        if call_oi == 0:
            return None

        return round(put_oi / call_oi, 4)

    except Exception:
        return None


def _download_pcr_for_date(date: datetime) -> float:
    """
    Tries both Bhavcopy formats for a given date.
    Returns PCR float or None.
    """
    # Try new format first (covers post-July 2024)
    df = _try_new_format(date)
    if not df.empty:
        pcr = _extract_pcr(df)
        if pcr is not None:
            return pcr

    # Fall back to old format (covers pre-July 2024)
    df = _try_old_format(date)
    if not df.empty:
        pcr = _extract_pcr(df)
        if pcr is not None:
            return pcr

    return None


# SYNTHETIC PCR — VIX-BASED FALLBACK

def compute_synthetic_pcr(vix_series: pd.Series) -> pd.Series:
    """
    VIX = 10  → PCR ≈ 0.53  (low fear, low PCR — greed)
    VIX = 15  → PCR ≈ 0.71  (neutral)
    VIX = 20  → PCR ≈ 0.88  (fear building)
    VIX = 25  → PCR ≈ 1.05  (fear)
    VIX = 30  → PCR ≈ 1.23  (high fear)
    """
    synthetic = 0.60 + (vix_series - 12) * 0.035
    # Clip to realistic PCR range (0.4 to 2.0)
    return synthetic.clip(0.4, 2.0)


# MAIN — BUILD FULL HISTORICAL PCR SERIES

def get_historical_pcr(start_date: str = None,
                       end_date: str   = None) -> pd.DataFrame:
    """
    Builds full historical PCR series combining:
    - Real Bhavcopy data (where available)
    - Synthetic VIX-based PCR (where Bhavcopy fails)

    This hybrid approach gives us complete coverage for
    the full 5-year history.
    """

    cache_path = os.path.join(config.RAW_DATA_DIR, "pcr_historical.csv")

    # --- Check cache ---
    if os.path.exists(cache_path):
        cached = pd.read_csv(
            cache_path, parse_dates=["Date"], index_col="Date"
        )
        days_old = (datetime.now() - cached.index[-1]).days
        if days_old <= 3:
            print(f"  ✅ PCR loaded from cache ({len(cached)} days)")
            return cached
        # Extend from last cached date
        start_date = cached.index[-1].strftime("%Y-%m-%d")
        existing   = cached
        print(f"  Extending cache from {start_date}...")
    else:
        existing = pd.DataFrame()
        if start_date is None:
            start_date = (
                datetime.today() - timedelta(days=365)
            ).strftime("%Y-%m-%d")

    if end_date is None:
        end_date = datetime.today().strftime("%Y-%m-%d")

    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt   = datetime.strptime(end_date,   "%Y-%m-%d")

    print(f"\n{'='*60}")
    print(f"  DOWNLOADING PCR: {start_date} → {end_date}")
    print(f"  Strategy: Real Bhavcopy + Synthetic fallback")
    print(f"{'='*60}\n")

    results      = []
    real_count   = 0
    synth_count  = 0
    current      = start_dt

    while current <= end_dt:

        # Skip weekends
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        pcr = _download_pcr_for_date(current)

        if pcr is not None:
            results.append({
                "Date":   current.strftime("%Y-%m-%d"),
                "PCR":    pcr,
                "Source": "real"
            })
            real_count += 1
        else:
            # Mark as needing synthetic fill
            results.append({
                "Date":   current.strftime("%Y-%m-%d"),
                "PCR":    None,
                "Source": "synthetic"
            })
            synth_count += 1

        # Progress every 20 trading days
        total = real_count + synth_count
        if total % 20 == 0:
            last_pcr = results[-1]["PCR"]
            pcr_str  = f"{last_pcr:.3f}" if last_pcr else "pending"
            print(f"  [{total:3d} days] {current.strftime('%Y-%m-%d')} "
                  f"| PCR: {pcr_str} "
                  f"| Real: {real_count} Synth: {synth_count}")

        current += timedelta(days=1)
        time.sleep(0.25)

    if not results:
        print("  ❌ No results at all — check internet connection")
        return pd.DataFrame()

    new_df              = pd.DataFrame(results)
    new_df["Date"]      = pd.to_datetime(new_df["Date"])
    new_df              = new_df.set_index("Date")

    # Combine with existing cache
    if not existing.empty:
        combined = pd.concat([existing, new_df])
        combined = combined[~combined.index.duplicated(keep="last")]
        combined = combined.sort_index()
    else:
        combined = new_df

    # Save intermediate result
    combined.to_csv(cache_path)

    print(f"\n  ✅ Download complete")
    print(f"     Real PCR values : {(combined['Source'] == 'real').sum()}")
    print(f"     Needs synthetic : {combined['PCR'].isna().sum()}")

    return combined


def build_pcr_series(vix_df: pd.DataFrame) -> pd.Series:
    """
    THE MASTER FUNCTION — builds the complete PCR series
    aligned to our VIX/NIFTY date index.

    STEPS:
    1. Load/download historical PCR
    2. Fill missing values with VIX-based synthetic PCR
    3. Align to vix_df's date index
    4. Return a clean PCR Series

    Parameters:
        vix_df : DataFrame containing 'VIX_Close' column
                 (our processed market data)

    Returns:
        pd.Series of PCR values indexed by date
    """

    print("\n" + "="*60)
    print("  BUILDING COMPLETE PCR SERIES")
    print("="*60)

    # Step 1 — get what we can from Bhavcopy
    start = vix_df.index[0].strftime("%Y-%m-%d")
    end   = vix_df.index[-1].strftime("%Y-%m-%d")
    pcr_raw = get_historical_pcr(start_date=start, end_date=end)

    # Step 2 — compute synthetic PCR from VIX for all dates
    synthetic = compute_synthetic_pcr(vix_df["VIX_Close"])

    # Step 3 — merge real PCR onto our date index
    if not pcr_raw.empty and "PCR" in pcr_raw.columns:
        real_pcr = pcr_raw["PCR"].reindex(vix_df.index)
    else:
        real_pcr = pd.Series(np.nan, index=vix_df.index)

    # Step 4 — fill gaps with synthetic
    # Where we have real data: use it
    # Where we don't: use VIX-derived synthetic
    final_pcr = real_pcr.fillna(synthetic)

    real_days  = real_pcr.notna().sum()
    synth_days = real_pcr.isna().sum()
    total_days = len(final_pcr)

    print(f"\n  PCR Series built:")
    print(f"     Total days      : {total_days}")
    print(f"     Real Bhavcopy   : {real_days} days "
          f"({100*real_days/total_days:.1f}%)")
    print(f"     Synthetic (VIX) : {synth_days} days "
          f"({100*synth_days/total_days:.1f}%)")
    print(f"     PCR range       : {final_pcr.min():.3f} → "
          f"{final_pcr.max():.3f}")
    print(f"     PCR mean        : {final_pcr.mean():.3f}")

    return final_pcr


def compute_pcr_score(pcr_series: pd.Series) -> pd.Series:
    """
    Converts PCR → Fear/Greed score (0-100).
    High PCR = high fear = low score. (Inverted, like VIX.)
    """
    pcr_percentile = pcr_series.rank(pct=True) * 100
    return (100 - pcr_percentile).clip(0, 100)


# TEST
if __name__ == "__main__":

    # Load processed data to get VIX series
    data_path = os.path.join(
        config.BASE_DIR, "data", "processed", "market_data_processed.csv"
    )
    df = pd.read_csv(data_path, index_col="Date", parse_dates=True)

    print("\n[Test 1] Building complete PCR series (last 90 days)...")
    # Test with just 90 days first for speed
    df_test = df.tail(90).copy()
    pcr = build_pcr_series(df_test)

    print("\n--- Last 10 PCR values ---")
    scores = compute_pcr_score(pcr)
    result = pd.DataFrame({
        "VIX":       df_test["VIX_Close"].tail(10),
        "PCR":       pcr.tail(10),
        "PCR_Score": scores.tail(10)
    })
    print(result.round(3))

    print("\n[Test 2] Verify synthetic formula...")
    print("VIX-to-PCR mapping (synthetic):")
    for vix_val in [10, 12, 15, 18, 20, 25, 30]:
        synth = 0.60 + (vix_val - 12) * 0.035
        print(f"  VIX={vix_val:2d} → PCR≈{synth:.3f}")