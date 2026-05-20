import pandas as pd
import numpy as np
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def compute_returns_fear_score(rolling_return: pd.Series) -> pd.Series:
    """
    Computes a 0-100 Fear/Greed score from 20-day rolling log return.
    """
    # Percentile rank — no inversion needed (positive return = greed)
    score = rolling_return.rank(pct=True) * 100
    return score


def add_returns_to_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds returns-based fear/greed score to the main DataFrame.
    Rolling_20d_Return already exists from data_processor.py.
    We just need to score it.
    """
    print("  Computing Returns Fear Score...")

    df["Returns_Score"] = compute_returns_fear_score(
        df["Rolling_20d_Return"]
    )

    valid = df["Returns_Score"].dropna()
    print(f"     Returns score computed: {len(valid)} valid values")
    print(f"     Score range: {valid.min():.1f} → {valid.max():.1f}")
    print(f"     Fear days (score < 30) : {(valid < 30).sum()}")
    print(f"     Greed days (score > 70): {(valid > 70).sum()}")

    return df


if __name__ == "__main__":
    path = os.path.join(config.BASE_DIR, "data", "processed",
                        "market_data_processed.csv")
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    df = add_returns_to_df(df)
    print("\n--- Returns Score Sample ---")
    print(df[["Nifty_Close", "Rolling_20d_Return",
              "Returns_Score"]].tail(10).round(3))