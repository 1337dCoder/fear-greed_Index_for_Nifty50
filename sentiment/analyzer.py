import pandas as pd
import numpy as np
import re
import os, sys
from datetime import datetime
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# FINANCE-SPECIFIC LEXICON
# VADER doesn't know finance. We teach it.
# These are ADDITIONAL scores on top of VADER's defaults.
# Positive = bullish/greed signal
# Negative = bearish/fear signal

FINANCE_LEXICON = {
    # Strong fear signals
    "crash":          -3.5,
    "crashed":        -3.5,
    "plunge":         -3.0,
    "plunged":        -3.0,
    "collapse":       -3.5,
    "bloodbath":      -3.8,
    "selloff":        -2.5,
    "sell-off":       -2.5,
    "freefall":       -3.5,
    "circuit breaker":-3.0,
    "lower circuit":  -3.0,
    "panic":          -3.0,
    "outflows":       -2.0,
    "recession":      -2.5,
    "default":        -3.0,
    "crisis":         -3.0,
    "tension":        -2.0,
    "conflict":       -2.0,
    "war":            -3.5,
    "attack":         -2.5,
    "inflation":      -1.5,
    "stagflation":    -3.0,
    "bear":           -2.0,
    "bearish":        -2.0,
    "downgrade":      -2.5,
    "cut":            -1.0,
    "slowdown":       -2.0,

    # Strong greed signals
    "surge":          +2.5,
    "surged":         +2.5,
    "rally":          +2.0,
    "rallied":        +2.0,
    "soar":           +2.5,
    "soared":         +2.5,
    "breakout":       +2.0,
    "all-time high":  +3.0,
    "record high":    +3.0,
    "inflows":        +2.0,
    "bull":           +2.0,
    "bullish":        +2.0,
    "upgrade":        +2.5,
    "buyback":        +1.5,
    "dividend":       +1.0,
    "profit":         +1.5,
    "growth":         +1.5,
    "recovery":       +2.0,
    "rebound":        +2.0,

    # Neutral/ambiguous (we give slight negative as caution)
    "volatile":       -1.0,
    "uncertainty":    -1.5,
    "caution":        -1.0,
    "watchful":       -0.5,
}


def preprocess_headline(text: str) -> str:
    #Cleans a headline for NLP processing.
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove special chars but keep hyphens (for "sell-off") and apostrophes
    text = re.sub(r"[^a-z0-9\s\-\']", " ", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def score_headline(text: str,
                   analyzer: SentimentIntensityAnalyzer) -> dict:

    cleaned = preprocess_headline(text)

    if not cleaned:
        return {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}

    scores = analyzer.polarity_scores(cleaned)
    return scores


def analyze_headlines(headlines_df: pd.DataFrame) -> dict:
    if headlines_df.empty:
        return {
            "score":          50.0,
            "compound_mean":  0.0,
            "positive_pct":   0.0,
            "negative_pct":   0.0,
            "neutral_pct":    1.0,
            "headline_count": 0,
            "top_fearful":    [],
            "top_greedy":     []
        }

    # Initialize VADER with finance lexicon
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(FINANCE_LEXICON)

    # Score every headline
    results = []
    for _, row in headlines_df.iterrows():
        scores = score_headline(row["headline"], analyzer)
        scores["headline"] = row["headline"]
        results.append(scores)

    scored_df = pd.DataFrame(results)

    # Classification
    scored_df["sentiment"] = "neutral"
    scored_df.loc[scored_df["compound"] >  0.05, "sentiment"] = "positive"
    scored_df.loc[scored_df["compound"] < -0.05, "sentiment"] = "negative"

    n           = len(scored_df)
    pos_pct     = (scored_df["sentiment"] == "positive").sum() / n
    neg_pct     = (scored_df["sentiment"] == "negative").sum() / n
    neu_pct     = (scored_df["sentiment"] == "neutral").sum()  / n

    # Weighted mean — extreme scores get more weight
    weights         = scored_df["compound"].abs() + 0.01
    weighted_mean   = np.average(scored_df["compound"], weights=weights)

    # Convert compound score (-1 to +1) → Fear/Greed (0 to 100)
    # compound = -1.0 → score = 0   (extreme fear)
    # compound =  0.0 → score = 50  (neutral)
    # compound = +1.0 → score = 100 (extreme greed)
    sentiment_score = (weighted_mean + 1.0) / 2.0 * 100

    # Most fearful headlines (lowest compound scores)
    top_fearful = (
        scored_df.nsmallest(3, "compound")["headline"].tolist()
    )

    # Most greedy headlines (highest compound scores)
    top_greedy = (
        scored_df.nlargest(3, "compound")["headline"].tolist()
    )

    return {
        "score":          round(sentiment_score, 2),
        "compound_mean":  round(weighted_mean, 4),
        "positive_pct":   round(pos_pct, 3),
        "negative_pct":   round(neg_pct, 3),
        "neutral_pct":    round(neu_pct, 3),
        "headline_count": n,
        "top_fearful":    top_fearful,
        "top_greedy":     top_greedy,
        "scored_df":      scored_df
    }


def get_current_sentiment() -> dict:
    """
    Master function — scrapes headlines and returns sentiment analysis.
    Falls back to sample headlines if scraping fails.

    Returns:
        dict with full sentiment analysis results
    """

    from sentiment.news_scraper import (
        scrape_pulse_headlines,
        get_fallback_headlines
    )

    print("\n" + "="*60)
    print("  NEWS SENTIMENT ANALYSIS")
    print("="*60)

    # Try live scraping first
    headlines_df = scrape_pulse_headlines()

    # Fall back to samples if needed
    if headlines_df.empty or len(headlines_df) < 5:
        print("  ℹ️  Live scraping insufficient — using fallback headlines")
        headlines_df = get_fallback_headlines()

    # Run analysis
    print(f"\n  Analyzing {len(headlines_df)} headlines...")
    result = analyze_headlines(headlines_df)

    # Print results
    score = result["score"]
    print(f"\n  ✅ SENTIMENT ANALYSIS COMPLETE")
    print(f"     Headlines analyzed : {result['headline_count']}")
    print(f"     Positive           : {result['positive_pct']*100:.1f}%")
    print(f"     Negative           : {result['negative_pct']*100:.1f}%")
    print(f"     Neutral            : {result['neutral_pct']*100:.1f}%")
    print(f"     Compound mean      : {result['compound_mean']:+.4f}")
    print(f"     Sentiment score    : {score:.1f}/100")

    if score < 35:
        label = "FEARFUL"
    elif score < 45:
        label = "SLIGHTLY FEARFUL"
    elif score < 55:
        label = "NEUTRAL"
    elif score < 65:
        label = "SLIGHTLY GREEDY"
    else:
        label = "GREEDY"

    print(f"     News sentiment     : {label}")

    if result["top_fearful"]:
        print(f"\n  Most fearful headlines:")
        for h in result["top_fearful"]:
            print(f" nope{h[:80]}")

    if result["top_greedy"]:
        print(f"\n  Most positive headlines:")
        for h in result["top_greedy"]:
            print(f"  yup {h[:80]}")

    return result


# Test
if __name__ == "__main__":
    result = get_current_sentiment()

    # Show full scored table
    if "scored_df" in result:
        df = result["scored_df"]
        print("\n--- ALL HEADLINES SCORED ---")
        pd.set_option("display.max_colwidth", 80)
        print(
            df[["headline", "compound", "sentiment"]]
            .sort_values("compound")
            .to_string(index=False)
        )