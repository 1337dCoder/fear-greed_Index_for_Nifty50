import sys
import os
import time
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config


def print_stage(n: int, title: str):
    print(f"\n{'='*60}")
    print(f"  STAGE {n}: {title}")
    print(f"{'='*60}")


def run_pipeline(quick: bool = False):

    start_time = time.time()

    print("\n" + "█"*60)
    print("  INDIA FEAR & GREED INDEX — FULL PIPELINE")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("*"*60)

    # Stage 1 — Download market data
    print_stage(1, "Market Data Download")

    if not quick:
        from utils.data_loader import download_all_data
        data = download_all_data()
        if data["nifty"].empty or data["vix"].empty:
            print(" Data download failed. Aborting.")
            return
    else:
        print("  [--quick mode] Skipping download, using cached data")

    # Stage 2 — Process and clean data
    print_stage(2, "Data Processing & Alignment")

    from utils.data_processor import process_and_save
    processed_df = process_and_save()

    if processed_df.empty:
        print(" Processing failed. Aborting.")
        return

    print(f"  Processed: {len(processed_df)} aligned trading days")

    # Stage 3 — Build composite index (includes PCR)
    print_stage(3, "Building Fear & Greed Composite Index")

    
    from models.composite import build_composite_index, save_composite_index
    from sentiment.analyzer import get_current_sentiment

    # Get today's news sentiment
    sentiment_result = get_current_sentiment()
    sentiment_score  = sentiment_result["score"]

    # Create a Series with today's score applied to all dates
    # (We only have today's live sentiment — historical is neutral)
    import pandas as pd
    sentiment_series = pd.Series(
        50.0, index=processed_df.index   # neutral for history
    )
    sentiment_series.iloc[-1] = sentiment_score  # today's real score

    fgi_df = build_composite_index(processed_df,
                                    sentiment_score=sentiment_series)

    save_composite_index(fgi_df)

    # Stage 4 — Print final reading
    print_stage(4, "Current Market Sentiment")

    latest = fgi_df.dropna(subset=["FGI_Score"]).iloc[-1]
    score  = latest["FGI_Score"]
    label  = latest["FGI_Label"]

    # Visual score bar
    filled  = int(score / 5)
    empty   = 20 - filled
    bar     = "█" * filled + "░" * empty
    label_colors = {
        "Extreme Fear":  "😨",
        "Fear":          "😟",
        "Neutral":       "😐",
        "Greed":         "😊",
        "Extreme Greed": "🤑",
    }
    emoji = label_colors.get(label, "❓")

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  Date  : {latest.name.strftime('%d %b %Y'):31s}│")
    print(f"  │  NIFTY : {latest['Nifty_Close']:,.0f}{' '*22}│")
    print(f"  │  VIX   : {latest['VIX_Close']:.2f}{' '*26}│")
    print(f"  │  PCR   : {latest['PCR']:.3f}{' '*25}│")
    print(f"  │  RSI   : {latest['RSI']:.1f}{' '*25}│")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  Score : {score:.1f}/100  [{bar}]  │")
    print(f"  │  Label : {emoji} {label:31s}│")
    print(f"  └─────────────────────────────────────────┘")

    # Stage 5 — Summary stats
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"   PIPELINE COMPLETE in {elapsed:.1f} seconds")
    print(f"  Dashboard: streamlit run app.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    quick_mode = "--quick" in sys.argv
    run_pipeline(quick=quick_mode)