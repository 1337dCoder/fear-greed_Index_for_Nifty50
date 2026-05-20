import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta
import sys

# Import our config — note the relative path approach
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def download_market_data(ticker: str, filename: str) -> pd.DataFrame:
    """
    Downloads historical OHLCV data for a given ticker from Yahoo Finance.

    WHAT IS OHLCV?
    Every trading day produces 5 key numbers:
    - Open:   Price at market open (9:15 AM IST for NSE)
    - High:   Highest price reached during the day
    - Low:    Lowest price reached during the day
    - Close:  Final price at market close (3:30 PM IST)
    - Volume: Total number of shares/contracts traded

    WHY ADJUSTED CLOSE?
    When a company pays dividends or splits its stock, historical prices
    are adjusted backwards so charts look continuous. We use 'Close'
    for index data (indices don't have dividends/splits to worry about).

    Parameters:
        ticker   : Yahoo Finance symbol (e.g. "^NSEI", "^INDIAVIX")
        filename : What to save the CSV as (e.g. "nifty_raw.csv")

    Returns:
        DataFrame with the downloaded data
    """

    # Calculate start date based on config
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=config.HISTORY_YEARS * 365)

    print(f"\n{'='*60}")
    print(f"Downloading: {ticker}")
    print(f"Period: {start_date.strftime('%Y-%m-%d')} → {end_date.strftime('%Y-%m-%d')}")
    print(f"{'='*60}")

    # yf.download is the core function from yfinance
    # auto_adjust=True adjusts for splits/dividends automatically
    # progress=True shows a download progress bar
    df = yf.download(
        tickers     = ticker,
        start       = start_date.strftime("%Y-%m-%d"),
        end         = end_date.strftime("%Y-%m-%d"),
        auto_adjust = True,
        progress    = True
    )

    # Check if we actually got data back
    if df.empty:
        print(f"❌ ERROR: No data returned for {ticker}")
        print("   Possible reasons:")
        print("   1. No internet connection")
        print("   2. Yahoo Finance is temporarily down")
        print("   3. Ticker symbol is wrong")
        return pd.DataFrame()

    # yfinance sometimes returns MultiIndex columns — flatten them
    # This happens when downloading multiple tickers at once
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Make sure the index (dates) is clean datetime format
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    # Save to raw data folder
    save_path = os.path.join(config.RAW_DATA_DIR, filename)
    df.to_csv(save_path)

    print(f"✅ Downloaded {len(df)} trading days of data")
    print(f"   Date range: {df.index[0].date()} → {df.index[-1].date()}")
    print(f"   Saved to: {save_path}")
    print(f"   Columns: {list(df.columns)}")

    return df


def load_raw_data(filename: str) -> pd.DataFrame:
    """
    Loads a previously downloaded CSV from the raw data folder.

    WHY HAVE THIS FUNCTION?
    We don't want to re-download from Yahoo Finance every time we run
    the project. Downloads are slow and Yahoo may rate-limit us.
    This function loads from local storage instead.

    Parameters:
        filename : Name of the CSV file to load

    Returns:
        DataFrame with Date as the index
    """

    file_path = os.path.join(config.RAW_DATA_DIR, filename)

    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        print(f"   Run download_market_data() first to create it.")
        return pd.DataFrame()

    df = pd.read_csv(file_path, index_col="Date", parse_dates=True)
    print(f"✅ Loaded {len(df)} rows from {filename}")
    return df


def download_all_data() -> dict:
    """
    Master function — downloads ALL market data we need in one call.

    Returns:
        Dictionary with keys 'nifty' and 'vix', values are DataFrames
    """

    print("\n" + "="*60)
    print("   FEAR & GREED INDEX — DATA DOWNLOAD")
    print("="*60)

    results = {}

    # Download NIFTY 50
    results["nifty"] = download_market_data(
        ticker   = config.NIFTY_TICKER,   # "^NSEI"
        filename = "nifty_raw.csv"
    )

    # Download India VIX
    results["vix"] = download_market_data(
        ticker   = config.VIX_TICKER,     # "^INDIAVIX"
        filename = "vix_raw.csv"
    )

    print("\n" + "="*60)
    print("   DOWNLOAD COMPLETE")
    print("="*60)

    return results


# =============================================================================
# WHAT HAPPENS WHEN YOU RUN THIS FILE DIRECTLY
# =============================================================================
# In Python, every file can be run as a standalone script.
# The block below only runs if you do: python utils/data_loader.py
# It does NOT run when another file imports this module.
# This is a standard Python pattern for testing individual modules.

if __name__ == "__main__":
    data = download_all_data()

    # Quick sanity check — print first 5 rows of each
    for name, df in data.items():
        if not df.empty:
            print(f"\n--- {name.upper()} (first 5 rows) ---")
            print(df.head())
            print(f"\n--- {name.upper()} (last 5 rows) ---")
            print(df.tail())