# fear-greed_Index_for_Nifty50
A quantitative sentiment analysis project for the Indian stock market built using real NSE market data, technical indicators, news sentiment analysis, ML models, and an interactive dashboard.

The idea behind the project was to build something similar to CNN’s Fear & Greed Index, but focused specifically on Indian markets using India VIX, NIFTY data, PCR, and Indian financial news.

---

## What the index measures

The index tries to estimate overall market sentiment on a scale from 0 to 100.

```text id="r9i14s"
0 ───── 25 ───── 45 ── 55 ───── 75 ───── 100
Extreme   Fear    Neutral   Greed   Extreme
 Fear                                  Greed
```

Lower values indicate panic/fear in the market while higher values indicate greed/euphoria.

---

## Signals used in the index

| Signal          | Description                               | Weight |
| --------------- | ----------------------------------------- | ------ |
| India VIX       | Market volatility / fear expectation      | 25%    |
| RSI (14)        | Momentum and overbought/oversold behavior | 20%    |
| Put-Call Ratio  | Options market sentiment                  | 20%    |
| Rolling Returns | 20-day market momentum                    | 15%    |
| Volume Spikes   | Conviction behind price moves             | 10%    |
| News Sentiment  | NLP analysis of financial headlines       | 10%    |

The final score is a weighted composite of all these signals.

---

## Features

* Historical Fear & Greed Index generation
* India VIX normalization
* RSI-based momentum scoring
* PCR extraction from NSE Bhavcopy
* Synthetic PCR fallback using VIX correlation
* News scraping from Zerodha Pulse
* NLP sentiment analysis using VADER + custom finance lexicon
* ML-based next-day market direction prediction
* Strategy backtesting engine
* Interactive Streamlit dashboard with Plotly visualizations

---

## Backtesting Results (2021–2026)

| Strategy   | Total Return | CAGR   | Sharpe | Max Drawdown |
| ---------- | ------------ | ------ | ------ | ------------ |
| Buy & Hold | +56.5%       | +9.7%  | 0.27   | -17.2%       |
| Contrarian | +33.3%       | +6.1%  | 0.01   | -16.5%       |
| Momentum   | +79.6%       | +12.8% | 0.82   | -7.5%        |

---

## ML Model Performance

Currently tested with:

* Logistic Regression
* Random Forest Classifier

Results are around ~54% directional accuracy on unseen test data, which is actually meaningful in noisy financial markets.

The model uses:

* technical indicators,
* sentiment momentum,
* volatility features,
* and regime-based features
  to predict the next trading day’s direction.

---

## Project Structure

```text id="bn9x0f"
fear_greed_index/
│
├── data/                # Raw and processed datasets
├── indicators/          # Technical indicator modules
├── sentiment/           # News scraping + NLP
├── models/              # Composite index + ML models
├── dashboard/           # Plotly dashboard components
├── backtesting/         # Strategy testing engine
├── utils/               # Shared helper functions
│
├── app.py               # Streamlit dashboard
├── run_pipeline.py      # Main pipeline runner
├── config.py            # Central config file
└── requirements.txt
```

---

## Running the project

### 1. Clone the repository

```bash id="fyd22s"
git clone https://github.com/YOUR_USERNAME/india-fear-greed-index.git
cd india-fear-greed-index
```

### 2. Create virtual environment

```bash id="rtuv07"
python -m venv venv
```

Activate it:

Windows:

```bash id="nx7h06"
venv\Scripts\activate
```

Mac/Linux:

```bash id="jlwmje"
source venv/bin/activate
```

---

### 3. Install dependencies

```bash id="1qcl1k"
pip install -r requirements.txt
```

---

### 4. Run the pipeline

```bash id="h1z21c"
python run_pipeline.py
```

This:

* downloads market data,
* computes indicators,
* generates the index,
* runs sentiment analysis,
* and saves processed outputs.

---

### 5. Launch dashboard

```bash id="cwjmr6"
streamlit run app.py
```

---

## Tech Stack

* Python
* Pandas / NumPy
* Scikit-learn
* Plotly
* Streamlit
* BeautifulSoup
* yfinance
* vaderSentiment

---

## Some things I’d improve next

* Replace VADER with FinBERT
* Add historical news database
* Add macroeconomic signals
* Improve PCR data reliability
* Add live market streaming
* Try sequence models like LSTMs/Transformers

---

## Limitations

* PCR partially relies on synthetic fallback values
* News sentiment is based on rule-based NLP
* Backtesting is simplified and does not include realistic slippage
* This is still a research/learning project, not a production trading system

---

## Disclaimer

This project is only for educational and research purposes.
It is not financial advice and should not be used directly for trading decisions.

---

## Author

Built as a personal quantitative finance + ML learning project covering:

* financial data engineering,
* technical indicators,
* NLP sentiment analysis,
* machine learning,
* strategy backtesting,
* and dashboard development.
