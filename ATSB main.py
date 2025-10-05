"""
Comprehensive Algorithmic Trading Backtesting Script
-----------------------------------------------------
Features:
1. Single-Asset Backtest: Detailed event-driven simulation.
2. Multi-Asset Backtest: Vectorized backtest for a portfolio.
3. Works for both single tickers and multiple tickers including NIFTY 50.
Author: Aman M
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def run_single_asset_backtest(ticker, start_date, end_date, short_window, long_window, initial_capital):
    print(f"\n--- 1️⃣ Downloading Data for {ticker} ---")
    data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)
    print("✅ Data Loaded Successfully.\n")

    signals = pd.DataFrame(index=data.index)
    signals['price'] = data['Close']
    signals['short_mavg'] = data['Close'].rolling(window=short_window, min_periods=1).mean()
    signals['long_mavg'] = data['Close'].rolling(window=long_window, min_periods=1).mean()

    signals['signal'] = 0.0
    signals.loc[signals.index[short_window:], 'signal'] = np.where(
        signals['short_mavg'][short_window:] > signals['long_mavg'][short_window:], 1.0, 0.0
    )
    signals['positions'] = signals['signal'].diff()

    portfolio = pd.DataFrame(index=signals.index).fillna(0.0)
    portfolio['cash'] = initial_capital
    portfolio['holdings'] = 0.0
    portfolio['total'] = initial_capital

    for i, (date, row) in enumerate(portfolio.iterrows()):
        if i > 0:
            portfolio.loc[date, 'cash'] = portfolio.iloc[i - 1]['cash']
            portfolio.loc[date, 'holdings'] = portfolio.iloc[i - 1]['holdings']

        if signals.loc[date, 'positions'] == 1.0:
            shares_to_buy = portfolio.loc[date, 'cash'] // signals.loc[date, 'price']
            if shares_to_buy > 0:
                buy_cost = shares_to_buy * signals.loc[date, 'price']
                portfolio.loc[date, 'holdings'] += buy_cost
                portfolio.loc[date, 'cash'] -= buy_cost
                print(f"   [{date.date()}] BUY: {int(shares_to_buy)} shares at ${signals.loc[date, 'price']:.2f}")

        elif signals.loc[date, 'positions'] == -1.0:
            if portfolio.iloc[i - 1]['holdings'] > 0:
                shares_held = portfolio.iloc[i - 1]['holdings'] / signals.iloc[i - 1]['price']
                sell_value = shares_held * signals.loc[date, 'price']
                portfolio.loc[date, 'cash'] += sell_value
                portfolio.loc[date, 'holdings'] = 0.0
                print(f"   [{date.date()}] SELL: {int(shares_held)} shares at ${signals.loc[date, 'price']:.2f}")

        if i > 0 and portfolio.iloc[i - 1]['holdings'] > 0:
            shares_held = portfolio.iloc[i - 1]['holdings'] / signals.iloc[i - 1]['price']
            portfolio.loc[date, 'holdings'] = shares_held * signals.loc[date, 'price']

        portfolio.loc[date, 'total'] = portfolio.loc[date, 'cash'] + portfolio.loc[date, 'holdings']

    total_return = (portfolio['total'].iloc[-1] / portfolio['total'].iloc[0] - 1) * 100
    portfolio['daily_return'] = portfolio['total'].pct_change()
    sharpe_ratio = (
        np.sqrt(252) * (portfolio['daily_return'].mean() / portfolio['daily_return'].std())
        if portfolio['daily_return'].std() != 0 else np.nan
    )
    portfolio['running_max'] = portfolio['total'].cummax()
    portfolio['drawdown'] = (portfolio['total'] / portfolio['running_max']) - 1
    max_drawdown = portfolio['drawdown'].min() * 100

    print(f"\nFinal Portfolio Value: ${portfolio['total'].iloc[-1]:,.2f}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
    print(f"Maximum Drawdown: {max_drawdown:.2f}%\n")

    plt.style.use('seaborn-v0_8-darkgrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle(f'{ticker} SMA Crossover Strategy ({short_window}/{long_window})', fontsize=16)

    (portfolio['total']).plot(ax=ax1, label='Strategy Portfolio', color='g', linewidth=2)
    (data['Close'] / data['Close'].iloc[0] * initial_capital).plot(ax=ax1, label=f'Buy & Hold {ticker}', color='b', linestyle='--')
    ax1.set_ylabel('Portfolio Value ($)')
    ax1.set_title('Portfolio Value vs. Buy & Hold')
    ax1.legend()

    signals[['price', 'short_mavg', 'long_mavg']].plot(ax=ax2)
    ax2.plot(signals.loc[signals.positions == 1.0].index,
             signals.short_mavg[signals.positions == 1.0],
             '^', markersize=12, color='g', label='Buy Signal')
    ax2.plot(signals.loc[signals.positions == -1.0].index,
             signals.short_mavg[signals.positions == -1.0],
             'v', markersize=12, color='r', label='Sell Signal')
    ax2.set_ylabel('Price ($)')
    ax2.set_title('Price, Moving Averages, and Trading Signals')
    ax2.legend()
    
    # FIX 1: Use tight_layout() without parameters to prevent overlapping text
    plt.tight_layout()
    plt.show()


def run_multi_asset_backtest(tickers, start_date, end_date, short_window, long_window, initial_capital):
    print(f"\n--- 1️⃣ Downloading Data for {', '.join(tickers)} ---")
    close = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)['Close']
    print("✅ Data Loaded Successfully.\n")

    # This will hold the final, correctly scaled portfolio values for each asset
    final_portfolios = pd.DataFrame(index=close.index)

    for ticker in tickers:
        print(f"📈 Processing {ticker} ...")
        
        # --- Create signals for one ticker at a time ---
        signals = pd.DataFrame(index=close.index)
        signals['price'] = close[ticker]
        # Forward-fill prices to handle non-trading days before calculating MAs
        signals['price'].fillna(method='ffill', inplace=True)

        signals['short_ma'] = signals['price'].rolling(window=short_window).mean()
        signals['long_ma'] = signals['price'].rolling(window=long_window).mean()
        signals['signal'] = np.where(signals['short_ma'] > signals['long_ma'], 1.0, 0.0)
        
        # --- Calculate returns for this ticker ---
        # Added fill_method=None to address the warning and fillna(0) to handle missing returns
        returns = signals['price'].pct_change(fill_method=None).fillna(0)
        strategy_returns = returns * signals['signal'].shift(1)
        
        # --- Calculate cumulative growth and scale to initial capital ---
        cumulative_growth = (1 + strategy_returns).cumprod()
        final_portfolios[ticker] = cumulative_growth * initial_capital

    # Drop initial rows where MAs were not yet calculated
    final_portfolios.dropna(inplace=True)
    
    # Create the total portfolio by averaging the individual asset portfolios
    final_portfolios['Total_Portfolio'] = final_portfolios[tickers].mean(axis=1)

    # --- Calculate Performance Metrics ---
    final_value = final_portfolios['Total_Portfolio'].iloc[-1]
    total_return = (final_value / initial_capital - 1) * 100
    years = (final_portfolios.index[-1] - final_portfolios.index[0]).days / 365.25
    annual_return = ((final_value / initial_capital) ** (1 / years) - 1) * 100

    print(f"\nFinal Portfolio Value: ${final_value:,.2f}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Annualized Return: {annual_return:.2f}%\n")

    # --- Plotting ---
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.figure(figsize=(15, 8))
    
    # Plot individual asset strategy performance
    for ticker in tickers:
        plt.plot(final_portfolios.index, final_portfolios[ticker], label=f'{ticker} Strategy', alpha=0.5)

    # Plot total portfolio performance
    plt.plot(final_portfolios.index, final_portfolios['Total_Portfolio'], label='Total Portfolio (Equal Weight)', linewidth=3, color='black')
    
    plt.title(f'Multi-Asset Moving Average Strategy ({short_window}/{long_window})', fontsize=16)
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value ($)')
    plt.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    start_date = '2020-01-01'
    end_date = '2024-12-31'
    short_window = 20
    long_window = 100
    initial_capital = 100000.0

    print("="*80)
    print("🚀 RUNNING SINGLE-ASSET DETAILED BACKTEST FOR NIFTY50")
    print("="*80)
    run_single_asset_backtest('^NSEI', start_date, end_date, short_window, long_window, initial_capital)

    print("\n\n" + "="*80)
    print("🌐 RUNNING MULTI-ASSET PORTFOLIO BACKTEST (Including NIFTY50)")
    print("="*80)
    run_multi_asset_backtest(['AAPL', 'MSFT', 'TSLA', '^NSEI'], start_date, end_date, short_window, long_window, initial_capital)