
# backtesting/strategy.py — Strategy backtesting engine
# 1. Contrarian strategy (buy fear, sell greed)
# 2. Momentum strategy  (follow the trend)  
# 3. Buy and hold       (passive benchmark)
#
# KEY METRICS WE COMPUTE:
# - Total Return       : How much did ₹1 lakh grow to?
# - CAGR               : Compound Annual Growth Rate
# - Sharpe Ratio       : Return per unit of risk taken
# - Max Drawdown       : Worst peak-to-trough loss
# - Win Rate           : % of trades that were profitable
# - Avg trade duration : How long positions were held

import pandas as pd
import numpy as np
import os, sys
import warnings
warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# CORE METRICS

def compute_cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Compound Annual Growth Rate.
    CAGR = (Final Value / Initial Value) ^ (1/years) - 1
    """
    total_return  = (1 + returns).prod()
    n_years       = len(returns) / periods_per_year
    if n_years <= 0 or total_return <= 0:
        return 0.0
    return float(total_return ** (1 / n_years) - 1)


def compute_sharpe(returns: pd.Series,
                   risk_free_rate: float = 0.065,
                   periods_per_year: int = 252) -> float:
    daily_rf = risk_free_rate / periods_per_year
    excess   = returns - daily_rf
    if returns.std() == 0:
        return 0.0
    return float(
        (excess.mean() / returns.std()) * np.sqrt(periods_per_year)
    )


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    """
    Maximum Drawdown — the worst peak-to-trough loss.
    Parameters:
        equity_curve : pd.Series of portfolio values over time
    """
    rolling_max = equity_curve.cummax()
    drawdown    = (equity_curve - rolling_max) / rolling_max
    return float(drawdown.min())


def compute_metrics(strategy_returns: pd.Series,
                    equity_curve: pd.Series,
                    trades: list,
                    name: str) -> dict:
    """
    Computes all performance metrics for a strategy.
    """

    # Filter to only days when we were invested (non-zero returns)
    invested_returns = strategy_returns[strategy_returns != 0]

    total_return = float((1 + strategy_returns).prod() - 1)
    cagr         = compute_cagr(strategy_returns)
    sharpe       = compute_sharpe(strategy_returns)
    max_dd       = compute_max_drawdown(equity_curve)
    volatility   = float(strategy_returns.std() * np.sqrt(252))

    # Trade analysis
    if trades:
        trade_df    = pd.DataFrame(trades)
        win_rate    = float((trade_df["return"] > 0).mean())
        avg_return  = float(trade_df["return"].mean())
        avg_duration= float(trade_df["duration"].mean())
        n_trades    = len(trades)
    else:
        win_rate     = 0.0
        avg_return   = 0.0
        avg_duration = 0.0
        n_trades     = 0

    return {
        "name":         name,
        "total_return": total_return,
        "cagr":         cagr,
        "sharpe":       sharpe,
        "max_drawdown": max_dd,
        "volatility":   volatility,
        "n_trades":     n_trades,
        "win_rate":     win_rate,
        "avg_trade_return": avg_return,
        "avg_duration":     avg_duration,
    }


# STRATEGY 1 — BUY AND HOLD (Benchmark)

def run_buy_and_hold(df: pd.DataFrame) -> dict:
    """
    Passive benchmark: buy on day 1, hold forever.
    This is what a NIFTY index fund investor does.
    Every active strategy must beat this to justify the effort.
    """

    returns      = df["Daily_Return"].fillna(0)
    equity_curve = (1 + returns).cumprod()

    metrics = compute_metrics(
        strategy_returns = returns,
        equity_curve     = equity_curve,
        trades           = [],
        name             = "Buy & Hold"
    )
    metrics["equity_curve"] = equity_curve
    metrics["returns"]      = returns

    return metrics


# STRATEGY 2 — CONTRARIAN (Fear & Greed based)

def run_contrarian_strategy(df: pd.DataFrame,
                             buy_threshold:  float = 30.0,
                             sell_threshold: float = 70.0,
                             transaction_cost: float = 0.001
                             ) -> dict:
    """
    Contrarian strategy based on Fear & Greed extremes.

    RULES:
    - Enter (Buy)  when FGI_Score < buy_threshold  (Extreme Fear)
    - Exit  (Sell) when FGI_Score > sell_threshold (Extreme Greed)
    - While not invested: sit in cash (earning risk-free rate)
    - Transaction cost applied on each entry and exit

    TRANSACTION COST:
    0.001 = 0.1% per trade (realistic for NSE: 0.05% brokerage
    + STT + SEBI charges ≈ 0.08-0.12% round trip)

    WHY CASH DURING NEUTRAL?
    The strategy says: only be in the market when sentiment gives
    a clear signal. Otherwise, wait. This reduces exposure and
    drawdown significantly vs always being invested.

    Parameters:
        buy_threshold    : FGI score below which we buy (default: 30)
        sell_threshold   : FGI score above which we sell (default: 70)
        transaction_cost : Cost per trade as decimal (default: 0.1%)
    """

    daily_rf = 0.065 / 252   # Daily risk-free return while in cash

    position       = 0        # 0 = cash, 1 = invested
    strategy_rets  = []
    equity         = 1.0
    equity_curve   = []
    trades         = []
    entry_price    = None
    entry_date     = None
    entry_day      = 0

    for i, (date, row) in enumerate(df.iterrows()):

        fgi    = row.get("FGI_Score", 50)
        ret    = row.get("Daily_Return", 0)

        if pd.isna(fgi) or pd.isna(ret):
            strategy_rets.append(0.0)
            equity_curve.append(equity)
            continue

        # --- ENTRY SIGNAL ---
        if position == 0 and fgi < buy_threshold:
            position   = 1
            entry_price = row.get("Nifty_Close", 0)
            entry_date  = date
            entry_day   = i
            # Pay transaction cost on entry
            equity     *= (1 - transaction_cost)

        # --- EXIT SIGNAL ---
        elif position == 1 and fgi > sell_threshold:
            position = 0
            exit_price = row.get("Nifty_Close", 0)
            # Pay transaction cost on exit
            equity *= (1 - transaction_cost)
            # Record trade
            trade_return = (exit_price - entry_price) / entry_price if entry_price else 0
            trades.append({
                "entry_date":  entry_date,
                "exit_date":   date,
                "entry_price": entry_price,
                "exit_price":  exit_price,
                "return":      trade_return,
                "duration":    i - entry_day,
                "entry_fgi":   df.loc[entry_date, "FGI_Score"] if entry_date in df.index else 0,
                "exit_fgi":    fgi,
            })

        # --- DAILY RETURN ---
        if position == 1:
            # Invested: earn market return
            daily_ret = ret if not pd.isna(ret) else 0
        else:
            # Cash: earn risk-free rate
            daily_ret = daily_rf

        equity *= (1 + daily_ret)
        strategy_rets.append(daily_ret)
        equity_curve.append(equity)

    strategy_returns = pd.Series(strategy_rets, index=df.index)
    equity_series    = pd.Series(equity_curve,  index=df.index)

    metrics = compute_metrics(
        strategy_returns = strategy_returns,
        equity_curve     = equity_series,
        trades           = trades,
        name             = f"Contrarian (Buy<{buy_threshold}, Sell>{sell_threshold})"
    )
    metrics["equity_curve"] = equity_series
    metrics["returns"]      = strategy_returns
    metrics["trades"]       = pd.DataFrame(trades) if trades else pd.DataFrame()

    return metrics


# STRATEGY 3 — MOMENTUM

def run_momentum_strategy(df: pd.DataFrame,
                           enter_threshold: float = 55.0,
                           exit_threshold:  float = 45.0,
                           transaction_cost: float = 0.001
                           ) -> dict:
    """
    Momentum strategy: follow the trend.

    RULES:
    - Buy  when FGI > 55 (greed building, market trending up)
    - Sell when FGI < 45 (fear building, market turning down)

    OPPOSITE of contrarian.
    Testing both lets us see which philosophy works better
    in Indian markets over our sample period.
    """

    daily_rf      = 0.065 / 252
    position      = 0
    strategy_rets = []
    equity        = 1.0
    equity_curve  = []
    trades        = []
    entry_price   = None
    entry_date    = None
    entry_day     = 0

    for i, (date, row) in enumerate(df.iterrows()):

        fgi = row.get("FGI_Score", 50)
        ret = row.get("Daily_Return", 0)

        if pd.isna(fgi) or pd.isna(ret):
            strategy_rets.append(0.0)
            equity_curve.append(equity)
            continue

        if position == 0 and fgi > enter_threshold:
            position    = 1
            entry_price = row.get("Nifty_Close", 0)
            entry_date  = date
            entry_day   = i
            equity     *= (1 - transaction_cost)

        elif position == 1 and fgi < exit_threshold:
            position   = 0
            exit_price = row.get("Nifty_Close", 0)
            equity    *= (1 - transaction_cost)
            trade_return = (exit_price - entry_price) / entry_price if entry_price else 0
            trades.append({
                "entry_date":  entry_date,
                "exit_date":   date,
                "entry_price": entry_price,
                "exit_price":  exit_price,
                "return":      trade_return,
                "duration":    i - entry_day,
                "entry_fgi":   df.loc[entry_date, "FGI_Score"] if entry_date in df.index else 0,
                "exit_fgi":    fgi,
            })

        daily_ret = ret if position == 1 else daily_rf
        equity   *= (1 + daily_ret)
        strategy_rets.append(daily_ret)
        equity_curve.append(equity)

    strategy_returns = pd.Series(strategy_rets, index=df.index)
    equity_series    = pd.Series(equity_curve,  index=df.index)

    metrics = compute_metrics(
        strategy_returns = strategy_returns,
        equity_curve     = equity_series,
        trades           = trades,
        name             = f"Momentum (Buy>{enter_threshold}, Sell<{exit_threshold})"
    )
    metrics["equity_curve"] = equity_series
    metrics["returns"]      = strategy_returns
    metrics["trades"]       = pd.DataFrame(trades) if trades else pd.DataFrame()

    return metrics




def run_full_backtest(df: pd.DataFrame) -> dict:
    print("\n" + "="*60)
    print("  BACKTESTING ENGINE — INDIA FEAR & GREED INDEX")
    print("="*60)

    df_clean = df.dropna(subset=["FGI_Score", "Daily_Return"]).copy()

    print(f"\n  Backtest period: {df_clean.index[0].date()} → "
          f"{df_clean.index[-1].date()}")
    print(f"  Trading days   : {len(df_clean)}")
    print(f"  Initial capital: ₹1,00,000")
    print(f"  Transaction cost: 0.1% per trade")

    # Run strategies
    print("\n  Running strategies...")
    bh         = run_buy_and_hold(df_clean)
    contrarian = run_contrarian_strategy(df_clean)
    momentum   = run_momentum_strategy(df_clean)

    results = {
        "buy_and_hold": bh,
        "contrarian":   contrarian,
        "momentum":     momentum,
    }

    #Comparision table
    print(f"\n{'='*60}")
    print(f"  STRATEGY COMPARISON RESULTS")
    print(f"{'='*60}")

    header = f"  {'Metric':<22} {'Buy&Hold':>12} {'Contrarian':>12} {'Momentum':>12}"
    print(header)
    print(f"  {'-'*58}")

    def fmt_pct(v):  return f"{v*100:+.1f}%"
    def fmt_dec(v):  return f"{v:.3f}"
    def fmt_int(v):  return f"{int(v)}"

    rows = [
        ("Total Return",  "total_return", fmt_pct),
        ("CAGR",          "cagr",         fmt_pct),
        ("Sharpe Ratio",  "sharpe",       fmt_dec),
        ("Max Drawdown",  "max_drawdown", fmt_pct),
        ("Volatility",    "volatility",   fmt_pct),
        ("Num Trades",    "n_trades",     fmt_int),
        ("Win Rate",      "win_rate",     fmt_pct),
        ("Avg Trade Ret", "avg_trade_return", fmt_pct),
    ]

    for label, key, fmt in rows:
        bh_val   = fmt(bh.get(key, 0))
        con_val  = fmt(contrarian.get(key, 0))
        mom_val  = fmt(momentum.get(key, 0))
        print(f"  {label:<22} {bh_val:>12} {con_val:>12} {mom_val:>12}")

    # Print trade log for contrarian strategy
    if not contrarian["trades"].empty:
        trades_df = contrarian["trades"]
        print(f"\n  CONTRARIAN TRADE LOG ({len(trades_df)} trades):")
        print(f"  {'Entry Date':<12} {'Exit Date':<12} "
              f"{'Entry FGI':>10} {'Exit FGI':>10} "
              f"{'Return':>10} {'Days':>6}")
        print(f"  {'-'*62}")

        for _, t in trades_df.iterrows():
            ret_str = f"{t['return']*100:+.1f}%"
            ret_sym = "✅" if t["return"] > 0 else "❌"
            print(f"  {str(t['entry_date'])[:10]:<12} "
                  f"{str(t['exit_date'])[:10]:<12} "
                  f"{t['entry_fgi']:>10.1f} "
                  f"{t['exit_fgi']:>10.1f} "
                  f"{ret_str:>10} "
                  f"{int(t['duration']):>5}d "
                  f"{ret_sym}")

    # Final verdict
    print(f"\n{'='*60}")
    print(f"  VERDICT")
    print(f"{'='*60}")

    con_cagr = contrarian["cagr"]
    bh_cagr  = bh["cagr"]
    mom_cagr = momentum["cagr"]

    best = max(
        [("Contrarian", con_cagr),
         ("Momentum",   mom_cagr),
         ("Buy&Hold",   bh_cagr)],
        key=lambda x: x[1]
    )

    print(f"  Best strategy by CAGR  : {best[0]} ({best[1]*100:.1f}%)")
    print(f"  Buy & Hold CAGR        : {bh_cagr*100:.1f}%")

    alpha = con_cagr - bh_cagr
    print(f"  Contrarian Alpha       : {alpha*100:+.1f}% per year")

    if contrarian["sharpe"] > bh["sharpe"]:
        print(f"  Risk-adjusted winner   : Contrarian "
              f"(Sharpe {contrarian['sharpe']:.2f} vs "
              f"{bh['sharpe']:.2f})")
    else:
        print(f"  Risk-adjusted winner   : Buy & Hold "
              f"(Sharpe {bh['sharpe']:.2f} vs "
              f"{contrarian['sharpe']:.2f})")

    print(f"\n  KEY INSIGHT:")
    if alpha > 0.02:
        print(f"  ✅ Contrarian strategy OUTPERFORMS buy & hold by "
              f"{alpha*100:.1f}% per year.")
        print(f"     Fear & Greed signals have real predictive value.")
    elif alpha > -0.02:
        print(f"  ➡️  Contrarian strategy MATCHES buy & hold.")
        print(f"     The index reduces risk (lower drawdown) without "
              f"sacrificing return.")
    else:
        print(f"  ⚠️  Buy & Hold outperforms in this period.")
        print(f"     This is common in sustained bull markets —")
        print(f"     sitting in cash during greed phases misses gains.")

    print(f"\n  IMPORTANT LIMITATIONS:")
    print(f"  • Backtest uses same data used to build the index")
    print(f"  • In-sample testing overstates real performance")
    print(f"  • Transaction costs are estimated, not exact")
    print(f"  • Past performance does not predict future results")
    print(f"{'='*60}")

    return results
def run_threshold_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tests contrarian strategy across different threshold combinations.

    WHY THIS MATTERS:
    Our choice of buy<30, sell>70 was intuitive, not empirically optimized.
    Maybe buy<35, sell>65 captures more trades and better returns.

    WARNING — OVERFITTING RISK:
    If we test 100 combinations and pick the best, we're overfitting.
    We test a small, logical set and report ALL results honestly.
    """

    print("\n" + "="*60)
    print("  THRESHOLD SENSITIVITY ANALYSIS")
    print("="*60)
    print("  Testing different buy/sell thresholds...")
    print(f"  {'Buy<':>6} {'Sell>':>6} {'CAGR':>8} "
          f"{'Sharpe':>8} {'MaxDD':>8} {'Trades':>8} {'WinRate':>8}")
    print(f"  {'-'*56}")

    results = []

    # Logical threshold pairs to test
    threshold_pairs = [
        (25, 75),   # Very strict — few trades
        (30, 70),   # Our current setting
        (35, 65),   # Moderate
        (40, 60),   # Aggressive — many trades
        (30, 65),   # Asymmetric — easier exit
        (35, 70),   # Asymmetric — easier entry
    ]

    for buy_t, sell_t in threshold_pairs:
        res = run_contrarian_strategy(
            df,
            buy_threshold  = buy_t,
            sell_threshold = sell_t
        )
        results.append({
            "buy_threshold":  buy_t,
            "sell_threshold": sell_t,
            "cagr":           res["cagr"],
            "sharpe":         res["sharpe"],
            "max_drawdown":   res["max_drawdown"],
            "n_trades":       res["n_trades"],
            "win_rate":       res["win_rate"],
        })

        marker = " ← current" if (buy_t, sell_t) == (30, 70) else ""
        print(f"  {buy_t:>6} {sell_t:>6} "
              f"{res['cagr']*100:>7.1f}% "
              f"{res['sharpe']:>8.3f} "
              f"{res['max_drawdown']*100:>7.1f}% "
              f"{res['n_trades']:>8} "
              f"{res['win_rate']*100:>7.1f}%"
              f"{marker}")

    return pd.DataFrame(results)


# Test
if __name__ == "__main__":

    fgi_path = os.path.join(
        config.BASE_DIR, "data", "processed", "fear_greed_index.csv"
    )
    df = pd.read_csv(fgi_path, index_col="Date", parse_dates=True)

    results = run_full_backtest(df)

    # Save equity curves for dashboard
    equity_df = pd.DataFrame({
        "Buy_Hold":   results["buy_and_hold"]["equity_curve"],
        "Contrarian": results["contrarian"]["equity_curve"],
        "Momentum":   results["momentum"]["equity_curve"],
    })
    save_path = os.path.join(
        config.BASE_DIR, "data", "processed", "backtest_results.csv"
    )
    equity_df.to_csv(save_path)
    print(f"\n  ✅ Equity curves saved to: {save_path}")