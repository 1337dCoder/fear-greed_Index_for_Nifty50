import requests
from bs4 import BeautifulSoup
import pandas as pd
import os, sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Add this list at the top of news_scraper.py after imports

# Keywords that make a headline relevant to Indian markets
FINANCE_KEYWORDS = [
    # Markets
    "nifty", "sensex", "market", "stock", "share", "equity",
    "bse", "nse", "index", "indices",
    # Economy
    "rbi", "gdp", "inflation", "rate", "economy", "fiscal",
    "rupee", "dollar", "forex", "currency",
    # Corporate
    "profit", "earnings", "revenue", "results", "quarter",
    "ipo", "fpo", "buyback", "dividend", "merger", "acquisition",
    # Flows
    "fii", "fpi", "dii", "inflow", "outflow", "investment",
    # Sentiment words in finance context
    "rally", "crash", "surge", "plunge", "fall", "rise",
    "bull", "bear", "volatile", "volatility", "vix",
    # Macro
    "budget", "tax", "interest", "bond", "yield", "crude", "oil",
    "gold", "silver", "commodity", "trade", "export", "import",
    # Sectors
    "bank", "banking", "it sector", "pharma", "auto", "realty",
    "infrastructure", "defence", "psu",
]


def is_finance_headline(headline: str) -> bool:
    """
    Returns True if headline is relevant to Indian financial markets.
    Simple keyword matching — fast and interpretable.
    """
    headline_lower = headline.lower()
    return any(kw in headline_lower for kw in FINANCE_KEYWORDS)

def scrape_pulse_headlines(max_headlines: int = config.MAX_HEADLINES
                           ) -> pd.DataFrame:
    """
    Scrapes latest financial headlines from Zerodha Pulse.

    HOW BeautifulSoup WORKS:
    1. requests.get() downloads the raw HTML of the page
    2. BeautifulSoup parses it into a tree structure
    3. We find elements by their HTML tags and CSS classes
    4. We extract the text content from those elements

    Returns:
        DataFrame with columns: headline, source, scraped_at
    """

    print(f"\n  Scraping Zerodha Pulse headlines...")

    try:
        response = requests.get(
            config.NEWS_URL,
            headers=config.HEADERS,
            timeout=15
        )

        if response.status_code != 200:
            print(f" Pulse returned {response.status_code}")
            return pd.DataFrame()

        # Parse HTML
        soup = BeautifulSoup(response.text, "lxml")

        headlines = []

        # Pulse uses <li> items inside a feed list
        # Each item has the headline in an <h2> or <a> tag
        # We try multiple selectors because sites change their HTML
        items = (
            soup.find_all("li", class_="item") or
            soup.find_all("div", class_="item") or
            soup.find_all("article")
        )

        for item in items[:max_headlines]:

            # Extract headline text
            title_tag = (
                item.find("h2") or
                item.find("h3") or
                item.find("a", class_="title")
            )
            if not title_tag:
                continue

            headline = title_tag.get_text(strip=True)
            if not headline or len(headline) < 10:
                continue

            # Extract source
            source_tag = item.find("span", class_="src")
            source = source_tag.get_text(strip=True) if source_tag else "Unknown"

            # Extract time
            time_tag = item.find("span", class_="time") or item.find("time")
            pub_time = time_tag.get_text(strip=True) if time_tag else ""

            headlines.append({
                "headline":   headline,
                "source":     source,
                "pub_time":   pub_time,
                "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })

        if not headlines:
            # Fallback: grab ALL anchor text that looks like headlines
            print("  ⚠️  Primary selectors found nothing — trying fallback...")
            all_links = soup.find_all("a")
            for link in all_links:
                text = link.get_text(strip=True)
                # Filter: headlines are usually 20-200 characters
                if 20 < len(text) < 200:
                    headlines.append({
                        "headline":   text,
                        "source":     "Pulse",
                        "pub_time":   "",
                        "scraped_at": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    })
                    if len(headlines) >= max_headlines:
                        break

        df = pd.DataFrame(headlines)

        # Remove duplicates
        df = df.drop_duplicates(subset=["headline"])

        print(f"  ✅ Scraped {len(df)} unique headlines")
        if len(df) > 0:
            print(f"     Sample: '{df['headline'].iloc[0][:70]}...'")


        # Filter for finance-relevant headlines only
        if not df.empty:
            df["is_finance"] = df["headline"].apply(is_finance_headline)
            finance_df = df[df["is_finance"]].drop(columns=["is_finance"])
            
            total     = len(df)
            kept      = len(finance_df)
            filtered  = total - kept
            
            print(f"  Finance filter: kept {kept}/{total} "
                  f"({filtered} non-finance headlines removed)")
            
            df = finance_df if len(finance_df) >= 5 else df
        
        return df

    except Exception as e:
        print(f"  ❌ Scraping error: {e}")
        return pd.DataFrame()


def get_fallback_headlines() -> pd.DataFrame:
    """
    Returns manually curated headlines for testing when scraping fails.
    These are representative of current market conditions (May 2026).
    Used only as a fallback — real scraping is always preferred.
    """

    sample_headlines = [
        "NIFTY falls on India-Pakistan tension, VIX surges to multi-month high",
        "RBI holds rates steady amid geopolitical uncertainty",
        "FII outflows continue for sixth straight session",
        "Sensex crashes 800 points on border tensions",
        "Market breadth negative, 3 stocks fall for every 1 that rises",
        "India GDP growth forecast cut by IMF citing global headwinds",
        "Defence stocks surge as government increases military spending",
        "Rupee hits record low against dollar amid capital outflows",
        "IT sector under pressure as US recession fears mount",
        "PSU banks lead market recovery on hopes of rate cut",
        "NIFTY support at 23000 crucial, analysts say",
        "Crude oil rise threatens India inflation outlook",
        "Foreign investors pull out over border conflict fears",
        "RBI governor says fundamentals strong despite market volatility",
        "Smallcap index enters bear market territory"
    ]

    df = pd.DataFrame({
        "headline":   sample_headlines,
        "source":     ["Fallback"] * len(sample_headlines),
        "pub_time":   [""] * len(sample_headlines),
        "scraped_at": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
                      * len(sample_headlines)
    })

    print(f"  Using {len(df)} fallback headlines for testing")
    return df