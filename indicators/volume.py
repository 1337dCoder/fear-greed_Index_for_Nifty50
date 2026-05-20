import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def compute_volume_spike(volume: pd.Series,
                         window:     int   = config.VOLUME_ROLLING_WINDOW,
                         multiplier: float = config.VOLUME_SPIKE_MULTIPLIER
                         ) -> pd.DataFrame:
    """
    Detects abnormal volume spikes relative to recent average.

    Parameters:
        volume     : pd.Series of daily volume values
        window     : Rolling window for average (default: 20 days)
        multiplier : How many times above average = spike (default: 1.5x)

    Returns:
        DataFrame with columns:
        - Volume_MA20     : 20-day moving average of volume
        - Volume_Ratio    : today's volume / 20-day average
        - Volume_Spike    : Boolean — True if ratio > multiplier
        - Volume_Spike_Dir: +1 (bullish spike) or -1 (bearish spike) or 0
    """

    result = pd.DataFrame(index=volume.index)

    # 20-day rolling average volume
    result["Volume_MA20"] = volume.rolling(window=window).mean()

    # Volume ratio: how many times above average is today?
    # ratio = 1.0 means exactly average
    # ratio = 2.0 means double the average → strong spike
    result["Volume_Ratio"] = volume / result["Volume_MA20"]

    # Boolean spike flag
    result["Volume_Spike"] = result["Volume_Ratio"] > multiplier

    return result


def compute_volume_fear_score(volume_df:    pd.DataFrame,
                              daily_return: pd.Series) -> pd.Series:
    """
    Converts volume data into a Fear & Greed score component.
    High volume + negative return = FEAR  → Low score (0-30)
    High volume + positive return = GREED → High score (70-100)
    Normal volume                 = NEUTRAL → Score near 50

    Parameters:
        volume_df    : DataFrame from compute_volume_spike()
        daily_return : pd.Series of daily price returns
    """

    ratio  = volume_df["Volume_Ratio"]
    spike  = volume_df["Volume_Spike"]

    # Base score starts at 50 (neutral)
    score = pd.Series(50.0, index=ratio.index)

    # Normalize volume ratio to a 0-1 intensity measure
    # Cap at 3x average (anything above is still "very high")
    intensity = (ratio.clip(upper=3.0) - 1.0) / 2.0  # 0 to 1

    # Direction from price return
    # Positive return → bullish → push score toward greed (100)
    # Negative return → bearish → push score toward fear (0)
    direction = np.sign(daily_return)  # +1, -1, or 0

    # Only adjust score on spike days
    # On spike days: score moves ±30 points based on direction
    score = score + spike * direction * intensity * 30

    return score.clip(0, 100)


def add_volume_to_df(df: pd.DataFrame) -> pd.DataFrame:
    print("  Computing Volume Spike indicators...")

    vol_df = compute_volume_spike(df["Nifty_Volume"])
    df["Volume_MA20"]  = vol_df["Volume_MA20"]
    df["Volume_Ratio"] = vol_df["Volume_Ratio"]
    df["Volume_Spike"] = vol_df["Volume_Spike"]
    df["Volume_Score"] = compute_volume_fear_score(
        vol_df, df["Daily_Return"]
    )

    spike_days = df["Volume_Spike"].sum()
    print(f"  ✅ Volume indicators computed")
    print(f"     Spike days detected : {spike_days} "
          f"({100*spike_days/len(df):.1f}% of trading days)")
    print(f"     Average volume ratio: {df['Volume_Ratio'].mean():.2f}x")

    return df


# Test directl
if __name__ == "__main__":
    processed_path = os.path.join(
        config.BASE_DIR, "data", "processed", "market_data_processed.csv"
    )
    df = pd.read_csv(processed_path, index_col="Date", parse_dates=True)
    df = add_volume_to_df(df)

    print("\n--- Volume Spike Days (last 15) ---")
    spike_days = df[df["Volume_Spike"] == True].tail(15)
    print(spike_days[["Nifty_Close", "Daily_Return",
                       "Volume_Ratio", "Volume_Score"]].round(3))