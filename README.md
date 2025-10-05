Algorithmic Trading Strategy Backtesting Engine

A comprehensive Python script for backtesting a Simple Moving Average (SMA) Crossover trading strategy. This engine is capable of running detailed simulations on a single asset as well as vectorized backtests on a multi-asset portfolio, including international assets with different trading calendars like the NYSE and NSE (NIFTY 50).

Key Features
📈 Single-Asset Backtest: A detailed, event-driven simulation that provides a granular look at strategy performance. It tracks cash, holdings, and executes trades based on precise share calculations.

🌐 Multi-Asset Portfolio Backtest: A fast, vectorized backtest for an equal-weight portfolio. It correctly handles assets from different international markets (e.g., USA and India) by managing non-overlapping trading days.

📊 Key Performance Metrics: Automatically calculates essential metrics to evaluate the strategy's effectiveness:

Total Return

Annualized Return

Sharpe Ratio (for single-asset)

Maximum Drawdown (for single-asset)

🎨 Rich Visualizations: Generates clear Matplotlib plots to visualize portfolio growth against a "Buy & Hold" baseline, and displays trading signals (buy/sell markers) on the price chart.

Strategy Implemented: SMA Crossover
The core strategy is the Simple Moving Average (SMA) Crossover. This is a classic trend-following strategy:

Buy Signal (Golden Cross): A "buy" signal is generated when the short-term moving average crosses above the long-term moving average.

Sell Signal (Death Cross): A "sell" signal is generated when the short-term moving average crosses below the long-term moving average.

The lengths of the short and long windows are easily configurable within the script.

Getting Started
Prerequisites
Ensure you have Python 3.9 or newer installed. You will need the following libraries:

yfinance

pandas

numpy

matplotlib

Installation
Clone the repository

Install the required packages:
pip install yfinance pandas numpy matplotlib

Running the Script
Execute the main script from your terminal to run both the single-asset and multi-asset backtests:

python ATSB main.py

How to Customize
You can easily modify the backtest parameters in the if __name__ == "__main__": block at the bottom of the nifty50.py script.

if __name__ == "__main__":
    # --- GENERAL SETTINGS ---
    start_date = '2020-01-01'
    end_date = '2024-12-31'
    short_window = 20
    long_window = 100
    initial_capital = 100000.0

    # --- SINGLE-ASSET BACKTEST ---
    # Change the ticker to any symbol available on Yahoo Finance
    run_single_asset_backtest(
        ticker='^NSEI',  # Example: NIFTY 50
        start_date=start_date,
        end_date=end_date,
        # ...
    )

    # --- MULTI-ASSET PORTFOLIO BACKTEST ---
    # Add or remove tickers from this list
    run_multi_asset_backtest(
        tickers=['AAPL', 'MSFT', 'TSLA', '^NSEI'],
        start_date=start_date,
        end_date=end_date,
        # ...
    )

Example Output
The script generates plots to visually represent the backtest results.

Single-Asset Backtest Analysis (^NSEI)
This plot shows the growth of the portfolio using the SMA Crossover strategy compared to simply buying and holding the NIFTY 50 index. The lower chart visualizes the exact buy (▲) and sell (▼) signals on the price trend.

Multi-Asset Portfolio Backtest Analysis
This plot displays the performance of the strategy applied to an equal-weight portfolio of AAPL, MSFT, TSLA, and ^NSEI. It shows the growth of the combined portfolio alongside the performance of the strategy on each individual asset.
