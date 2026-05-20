import pandas as pd
import numpy as np
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from indicators.rsi     import add_rsi_to_df
from indicators.volume  import add_volume_to_df
from indicators.vix     import add_vix_to_df
from indicators.returns import add_returns_to_df
from sentiment.pcr_fetcher import build_pcr_series, compute_pcr_score


def classify_score(score: float) -> str:
    for label, (low, high) in config.THRESHOLDS.items():
        if low <= score < high:
            return label
    return "Extreme Greed"


def build_composite_index(df: pd.DataFrame,
                          sentiment_score: pd.Series = None
                          ) -> pd.DataFrame:
    """
    Builds the complete Fear & Greed Index including PCR.

    PIPELINE:
    1. Compute all technical indicators
    2. Build PCR series (real + synthetic)
    3. Compute weighted composite
    4. Add labels and derived columns
    """

    print("\n" + "="*60)
    print("  BUILDING FEAR & GREED COMPOSITE INDEX")
    print("="*60)

    # Step 1 — Technical indicators
    print("\n[Step 1] Computing technical indicators...")
    df = add_vix_to_df(df)
    df = add_rsi_to_df(df)
    df = add_volume_to_df(df)
    df = add_returns_to_df(df)

    # Step 2 — PCR (real Bhavcopy + synthetic VIX fallback)
    print("\n[Step 2] Building PCR series...")
    pcr_series        = build_pcr_series(df)
    df["PCR"]         = pcr_series
    df["PCR_Score"]   = compute_pcr_score(pcr_series)
    print(f"  ✅ PCR integrated | Score range: "
          f"{df['PCR_Score'].min():.1f} → {df['PCR_Score'].max():.1f}")

    # Step 3 — Handle optional sentiment signal
    print("\n[Step 3] Handling signal availability...")
    weights = config.WEIGHTS.copy()

    available_scores = {
        "vix":     df["VIX_Score"],
        "rsi":     df["RSI_Score"],
        "returns": df["Returns_Score"],
        "volume":  df["Volume_Score"],
        "pcr":     df["PCR_Score"],
    }

    if sentiment_score is not None:
        df["Sentiment_Score"]         = sentiment_score
        available_scores["sentiment"] = df["Sentiment_Score"]
        print("  ✅ News sentiment included")
    else:
        print("  ⚠️  Sentiment not yet available — redistributing weight")
        sent_w   = weights.pop("sentiment")
        remain   = [k for k in weights if k in available_scores]
        r_total  = sum(weights[s] for s in remain)
        for s in remain:
            weights[s] += sent_w * (weights[s] / r_total)

    # Show final weights
    total_w = sum(weights[k] for k in available_scores if k in weights)
    print(f"\n  Active weights (sum={total_w:.4f}):")
    for sig, w in weights.items():
        if sig in available_scores:
            print(f"      {sig:12s}: {w:.3f} ({w*100:.1f}%)")

    # Step 4 — Weighted composite score
    print("\n[Step 4] Computing weighted composite...")
    df["FGI_Score"] = 0.0

    for signal, series in available_scores.items():
        if signal not in weights:
            continue
        w      = weights[signal]
        filled = series.fillna(50)
        df["FGI_Score"] += w * filled

    df["FGI_Score"] = df["FGI_Score"].clip(0, 100).round(2)

    # Step 5 — Labels, smoothing, ML target
    print("\n[Step 5] Adding labels and derived columns...")
    df["FGI_Label"]       = df["FGI_Score"].apply(classify_score)
    df["FGI_Smooth"]      = df["FGI_Score"].rolling(5).mean().round(2)
    df["Next_Day_Return"] = df["Daily_Return"].shift(-1)
    df["Target"]          = (df["Next_Day_Return"] > 0).astype(int)

    # Step 6 — Summary
    valid = df["FGI_Score"].dropna()
    print(f"\n{'='*60}")
    print(f"  FEAR & GREED INDEX — FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  Trading days : {len(valid)}")
    print(f"  Score range  : {valid.min():.1f} → {valid.max():.1f}")
    print(f"  Average      : {valid.mean():.1f}")
    print(f"\n  Distribution:")
    order = ["Extreme Fear","Fear","Neutral","Greed","Extreme Greed"]
    counts = df["FGI_Label"].value_counts()
    for label in order:
        n   = counts.get(label, 0)
        pct = 100 * n / len(df)
        bar = "█" * int(pct / 2)
        print(f"      {label:15s}: {n:4d} ({pct:5.1f}%) {bar}")

    latest = df.dropna(subset=["FGI_Score"]).iloc[-1]
    print(f"\n  Latest reading ({latest.name.date()}):")
    print(f"      Score : {latest['FGI_Score']:.1f}")
    print(f"      Label : {latest['FGI_Label']}")
    print(f"      NIFTY : {latest['Nifty_Close']:.0f}")
    print(f"      VIX   : {latest['VIX_Close']:.2f}")
    print(f"      PCR   : {latest['PCR']:.3f}")
    print(f"{'='*60}")

    return df


def save_composite_index(df: pd.DataFrame) -> str:
    path = os.path.join(config.PROCESSED_DIR, "fear_greed_index.csv")
    df.to_csv(path)
    print(f"\n  ✅ Saved to: {path}")
    return path


if __name__ == "__main__":
    data_path = os.path.join(
        config.BASE_DIR, "data", "processed", "market_data_processed.csv"
    )
    df = pd.read_csv(data_path, index_col="Date", parse_dates=True)
    df = build_composite_index(df)
    save_composite_index(df)

    print("\n--- LAST 10 DAYS ---")
    cols = ["Nifty_Close","VIX_Close","RSI","PCR",
            "FGI_Score","FGI_Smooth","FGI_Label"]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(df[cols].tail(10).round(3))