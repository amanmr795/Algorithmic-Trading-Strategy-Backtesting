# ==========================================================
# Algorithmic Trading Strategy Backtesting
# Strategy: Moving Average Crossover
# Author: Aman
# ==========================================================

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')

# -----------------------------
# 1️⃣ Parameters
# -----------------------------
ticker = 'AAPL'
start_date = '2020-01-01'
end_date = '2024-12-31'
short_window = 20
long_window = 50
initial_capital = 100000.0

print(f"\n=== Algorithmic Backtest for {ticker} ({start_date} → {end_date}) ===\n")

# -----------------------------
# 2️⃣ Data Download & Cleaning
# -----------------------------
data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)

# Flatten columns if MultiIndex
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

print("✅ Data Loaded Successfully\n")
print("Data Preview:\n", data.head(), "\n")

# -----------------------------
# 3️⃣ Generate Signals
# -----------------------------
signals = pd.DataFrame(index=data.index)
signals['price'] = data['Close']
signals['short_mavg'] = data['Close'].rolling(window=short_window).mean()
signals['long_mavg'] = data['Close'].rolling(window=long_window).mean()

# Buy signal = 1, Sell signal = 0
signals['signal'] = 0.0
signals.iloc[short_window:, signals.columns.get_loc('signal')] = np.where(
    signals['short_mavg'].iloc[short_window:] > signals['long_mavg'].iloc[short_window:], 1.0, 0.0
)
signals['positions'] = signals['signal'].diff()

print("✅ Signals Generated\n")
print("Signals & Positions Preview:\n", signals.head(10), "\n")

# -----------------------------
# 4️⃣ Backtesting Engine
# -----------------------------
positions = pd.DataFrame(index=signals.index).fillna(0.0)
positions[ticker] = 1000 * signals['signal']

portfolio = positions.multiply(signals['price'], axis=0)
portfolio['holdings'] = portfolio.sum(axis=1)
portfolio['cash'] = initial_capital - (positions.diff().multiply(signals['price'], axis=0)).sum(axis=1).cumsum()
portfolio['total'] = portfolio['cash'] + portfolio['holdings']

# Print sample buy/sell points
buy_signals = signals.loc[signals.positions == 1.0]
sell_signals = signals.loc[signals.positions == -1.0]

print("✅ Trade Signals:")
for date, row in buy_signals.iterrows():
    print(f"[{date.date()}] BUY at ${row.price:.2f}")
for date, row in sell_signals.iterrows():
    print(f"[{date.date()}] SELL at ${row.price:.2f}")

# -----------------------------
# 5️⃣ Performance Metrics
# -----------------------------
total_return = (portfolio['total'].iloc[-1] / portfolio['total'].iloc[0] - 1) * 100
returns = portfolio['total'].pct_change().dropna()
sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252)
max_drawdown = ((portfolio['total'] / portfolio['total'].cummax()) - 1).min() * 100

print("\n📊 Performance Metrics:")
print(f"Total Return: {total_return:.2f}%")
print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
print(f"Maximum Drawdown: {max_drawdown:.2f}%\n")

# -----------------------------
# 6️⃣ Visualization
# -----------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
fig.suptitle(f'{ticker} Moving Average Crossover Strategy (2020–2024)', fontsize=14, fontweight='bold')

# Portfolio value vs Buy & Hold
ax1.plot(portfolio['total'], label='Strategy Portfolio', color='g', linewidth=2)
ax1.plot(data['Close'] / data['Close'].iloc[0] * initial_capital, label='Buy & Hold', color='b', linestyle='--')
ax1.set_ylabel('Portfolio Value ($)')
ax1.legend()
ax1.grid(True, linestyle='--', linewidth=0.8)

# Price & Signals
ax2.plot(data.index, data['Close'], label='Close Price', color='k', alpha=0.7)
ax2.plot(signals['short_mavg'], label='Short MA (20)', color='orange')
ax2.plot(signals['long_mavg'], label='Long MA (50)', color='purple')
ax2.scatter(signals.loc[signals.positions == 1.0].index, signals.short_mavg[signals.positions == 1.0],
            marker='^', color='green', s=100, label='Buy Signal')
ax2.scatter(signals.loc[signals.positions == -1.0].index, signals.short_mavg[signals.positions == -1.0],
            marker='v', color='red', s=100, label='Sell Signal')
ax2.set_ylabel('Price ($)')
ax2.legend()
ax2.grid(True, linestyle='--', linewidth=0.8)

plt.tight_layout()
plt.show()

print("✅ Backtest Complete! Visualization Displayed.\n")

