import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def compute_rsi(prices: pd.Series,
                window: int = config.RSI_WINDOW) -> pd.Series:
    # Step 1 — Compute daily price changes
    # diff() = today's price minus yesterday's price
    delta = prices.diff()

    # Step 2 — Separate gains and losses
    # For gains: keep positive changes, replace negatives with 0
    # For losses: keep negative changes (as positive number), replace positives with 0
    gains  = delta.clip(lower=0)         
    losses = (-delta).clip(lower=0)       # ex: -100 becomes +100, +200 becomes 0

    # Step 3 — Exponential Moving Average (Wilder's smoothing)
    # ewm = Exponential Weighted Moving average
    # com = center-of-mass, relates to the period like this:
    #       com = window - 1  (Wilder's specific formula)
    # adjust=False: use the recursive EMA formula (standard Wilder method)
    # min_periods=window: don't output values until we have enough history
    avg_gain = gains.ewm(
        com         = window - 1,
        adjust      = False,
        min_periods = window
    ).mean()

    avg_loss = losses.ewm(
        com         = window - 1,
        adjust      = False,
        min_periods = window
    ).mean()

    # Step 4 — Compute Relative Strength (RS)
    # RS = Average Gain / Average Loss
    rs = avg_gain / (avg_loss + 1e-10)

    # Step 5 — RSI formula
    rsi = 100 - (100 / (1 + rs))

    return rsi


def compute_rsi_fear_score(rsi: pd.Series) -> pd.Series:
    
    # A RSI of 5 vs 15 shouldn't make a huge difference in our index, we clip to 20-80 rsi in our project
    score = rsi.clip(lower=20, upper=80)

    # Rescale clipped 20-80 range to 0-100
    score = (score - 20) / (80 - 20) * 100

    return score


def add_rsi_to_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds RSI and RSI fear score to the main DataFrame.
    Parameters:
        df : Processed market DataFrame with 'Nifty_Close' column
    """

    print("  Computing RSI...")

    df["RSI"] = compute_rsi(df["Nifty_Close"])
    df["RSI_Score"] = compute_rsi_fear_score(df["RSI"])

    # Stats report
    valid_rsi = df["RSI"].dropna()
    print(f"  ✅ RSI computed: {len(valid_rsi)} valid values")
    print(f"     RSI range   : {valid_rsi.min():.1f} → {valid_rsi.max():.1f}")
    print(f"     RSI mean    : {valid_rsi.mean():.1f}")
    print(f"     Days < 30   : {(valid_rsi < 30).sum()} (Fear zones)")
    print(f"     Days > 70   : {(valid_rsi > 70).sum()} (Greed zones)")

    return df

#Testing 
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Load processed data
    processed_path = os.path.join(
        config.BASE_DIR, "data", "processed", "market_data_processed.csv"
    )
    df = pd.read_csv(processed_path, index_col="Date", parse_dates=True)

    # Compute RSI
    df = add_rsi_to_df(df)

    # Print last 10 values
    print("\n--- Last 10 RSI Values ---")
    print(df[["Nifty_Close", "RSI", "RSI_Score"]].tail(10).round(2))

    # --- Simple visualization ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Plot 1 — NIFTY price
    ax1.plot(df.index, df["Nifty_Close"], color="steelblue", linewidth=1.2)
    ax1.set_title("NIFTY 50 — Closing Price", fontweight="bold")
    ax1.set_ylabel("Price (INR)")
    ax1.grid(True, alpha=0.3)

    # Plot 2 — RSI with zones
    ax2.plot(df.index, df["RSI"], color="purple", linewidth=1.2, label="RSI(14)")

    # Overbought zone (red shading above 70)
    ax2.axhline(y=70, color="red",   linestyle="--", alpha=0.7, label="Overbought (70)")
    ax2.axhline(y=30, color="green", linestyle="--", alpha=0.7, label="Oversold (30)")
    ax2.axhline(y=50, color="gray",  linestyle=":",  alpha=0.5, label="Neutral (50)")

    # Fill fear and greed zones
    ax2.fill_between(df.index, 70, 100,
                     where=(df["RSI"] >= 70),
                     color="red", alpha=0.1, label="Greed Zone")
    ax2.fill_between(df.index, 0, 30,
                     where=(df["RSI"] <= 30),
                     color="green", alpha=0.1, label="Fear Zone")

    ax2.set_title("RSI(14) — Momentum Indicator", fontweight="bold")
    ax2.set_ylabel("RSI Value")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(config.BASE_DIR, "data", "processed", "rsi_chart.png"),
                dpi=150, bbox_inches="tight")
    print("\n✅ Chart saved to data/processed/rsi_chart.png")
    plt.show()