import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def compute_vix_fear_score(vix: pd.Series) -> pd.Series:
    """
    Converts India VIX into a Fear & Greed score (0-100).
    If today's VIX is at the 90th percentile of all historical VIX values,
    it means 90% of historical days had LOWER VIX than today.
    Score = 100 - percentile_rank
    (because high VIX = high fear = LOW score)
    Parameters:
        vix : pd.Series of India VIX daily values
    """

    # Compute percentile rank for each VIX value
    # rank(pct=True) gives each value its percentile position (0.0 to 1.0)
    # This is computed RELATIVE TO ALL DATA IN THE SERIES
    # meaning it uses the full history to calibrate itself
    vix_percentile = vix.rank(pct=True) * 100  # Scale to 0-100

    # Invert: high VIX percentile = high fear = LOW score
    score = 100 - vix_percentile

    return score


def add_vix_to_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds smoothed VIX and VIX fear score to the main DataFrame.
    A 5-day smooth removes that noise while keeping real trend.

    Parameters:
        df : Processed market DataFrame with 'VIX_Close' column
    """

    print("  Computing VIX Fear Score...")

    # Smooth VIX over 5 days
    df["VIX_Smooth"] = df["VIX_Close"].rolling(
        window=config.VIX_SMOOTHING_WINDOW
    ).mean()

    # Score based on smoothed VIX
    df["VIX_Score"] = compute_vix_fear_score(df["VIX_Smooth"])

    print(f"  ✅ VIX score computed")
    print(f"     VIX range    : {df['VIX_Close'].min():.1f} → "
          f"{df['VIX_Close'].max():.1f}")
    print(f"     Score range  : {df['VIX_Score'].min():.1f} → "
          f"{df['VIX_Score'].max():.1f}")
    print(f"     Extreme Fear days (VIX > 25): "
          f"{(df['VIX_Close'] > 25).sum()}")
    print(f"     Extreme Greed days (VIX < 12): "
          f"{(df['VIX_Close'] < 12).sum()}")

    return df



# Test direct
if __name__ == "__main__":
    processed_path = os.path.join(
        config.BASE_DIR, "data", "processed", "market_data_processed.csv"
    )
    df = pd.read_csv(processed_path, index_col="Date", parse_dates=True)
    df = add_vix_to_df(df)

    print("\n--- VIX Score Sample (10 highest fear days) ---")
    fear_days = df.nsmallest(10, "VIX_Score")
    print(fear_days[["Nifty_Close", "VIX_Close",
                      "VIX_Smooth", "VIX_Score"]].round(2))

    print("\n--- VIX Score Sample (10 highest greed days) ---")
    greed_days = df.nlargest(10, "VIX_Score")
    print(greed_days[["Nifty_Close", "VIX_Close",
                       "VIX_Smooth", "VIX_Score"]].round(2))