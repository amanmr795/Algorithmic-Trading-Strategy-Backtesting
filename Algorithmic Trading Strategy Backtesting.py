import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

# ----------------------------------------------
# 1️⃣ Download Historical Data
# ----------------------------------------------
ticker = 'AAPL'
start_date = '2020-01-01'
end_date = '2024-12-31'

# Download stock data
data = yf.download(ticker, start=start_date, end=end_date)

# Flatten multi-level columns (if yfinance returns them)
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

print("Historical Data Head:")
print(data.head())

# ----------------------------------------------
# 2️⃣ Generate Trading Signals (SMA Crossover)
# ----------------------------------------------
short_window = 42
long_window = 252

signals = pd.DataFrame(index=data.index)
signals['price'] = data['Close']

# Calculate moving averages
signals['short_mavg'] = data['Close'].rolling(window=short_window, min_periods=1).mean()
signals['long_mavg'] = data['Close'].rolling(window=long_window, min_periods=1).mean()

# Generate buy/sell signals
signals['signal'] = 0.0
signals.loc[signals.index[short_window:], 'signal'] = np.where(
    signals['short_mavg'][short_window:] > signals['long_mavg'][short_window:], 1.0, 0.0
)

# Position changes (buy/sell points)
signals['positions'] = signals['signal'].diff()

print("\nSignals and Positions Head:")
print(signals.head(10))
print("\nSample Buy/Sell Signals:")
print(signals[signals['positions'] != 0].head())

# ----------------------------------------------
# 3️⃣ Portfolio Simulation (Manual Backtest)
# ----------------------------------------------
initial_capital = 100000.0

portfolio = pd.DataFrame(index=signals.index).fillna(0.0)
portfolio['cash'] = initial_capital
portfolio['holdings'] = 0.0
portfolio['total'] = initial_capital

positions = pd.DataFrame(index=signals.index).fillna(0.0)
positions[ticker] = signals['signal']
pos_diff = positions.diff()

for i, (date, row) in enumerate(portfolio.iterrows()):
    if i > 0:
        portfolio.loc[date, 'cash'] = portfolio.iloc[i-1]['cash']
        portfolio.loc[date, 'holdings'] = portfolio.iloc[i-1]['holdings']

    # BUY
    if pos_diff.loc[date][ticker] == 1.0:
        shares_to_buy = portfolio.loc[date, 'cash'] // signals.loc[date, 'price']
        buy_cost = shares_to_buy * signals.loc[date, 'price']
        portfolio.loc[date, 'holdings'] += buy_cost
        portfolio.loc[date, 'cash'] -= buy_cost
        print(f"[{date.date()}] BUY: {int(shares_to_buy)} shares at ${signals.loc[date, 'price']:.2f}")

    # SELL
    elif pos_diff.loc[date][ticker] == -1.0:
        shares_held = portfolio.loc[date, 'holdings'] / signals.iloc[i-1]['price']
        sell_value = shares_held * signals.loc[date, 'price']
        portfolio.loc[date, 'cash'] += sell_value
        portfolio.loc[date, 'holdings'] = 0.0
        print(f"[{date.date()}] SELL: {int(shares_held)} shares at ${signals.loc[date, 'price']:.2f}")

    # Update holdings value
    if i > 0 and portfolio.iloc[i-1]['holdings'] > 0:
        shares_held = portfolio.iloc[i-1]['holdings'] / signals.iloc[i-1]['price']
        portfolio.loc[date, 'holdings'] = shares_held * signals.loc[date, 'price']

    # Update total value
    portfolio.loc[date, 'total'] = portfolio.loc[date, 'cash'] + portfolio.loc[date, 'holdings']

print("\nFinal Portfolio Snapshot:")
print(portfolio.tail())

# ----------------------------------------------
# 4️⃣ Performance Metrics
# ----------------------------------------------
total_return = (portfolio['total'][-1] / portfolio['total'][0] - 1) * 100
portfolio['daily_return'] = portfolio['total'].pct_change()

sharpe_ratio = (
    np.sqrt(252) * (portfolio['daily_return'].mean() / portfolio['daily_return'].std())
    if portfolio['daily_return'].std() != 0 else np.nan
)

portfolio['running_max'] = portfolio['total'].cummax()
portfolio['drawdown'] = (portfolio['total'] / portfolio['running_max']) - 1
max_drawdown = portfolio['drawdown'].min() * 100

print(f"\nTotal Return: {total_return:.2f}%")
print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
print(f"Maximum Drawdown: {max_drawdown:.2f}%")

# ----------------------------------------------
# 5️⃣ Visualization
# ----------------------------------------------
plt.style.use('seaborn-v0_8-darkgrid')
fig = plt.figure(figsize=(14, 10))
fig.suptitle(f'{ticker} SMA Crossover Strategy ({short_window}/{long_window})', fontsize=16)

# Portfolio vs Buy & Hold
ax1 = plt.subplot(2, 1, 1)
portfolio['total'].plot(ax=ax1, label='Strategy Portfolio Value', color='g', linewidth=2)
(data['Close'] / data['Close'][0] * initial_capital).plot(ax=ax1, label='Buy & Hold', color='b', linestyle='--')
ax1.set_ylabel('Portfolio Value ($)')
ax1.set_title('Portfolio Value Over Time')
ax1.legend()
ax1.grid(True)

# Price + SMAs + Signals
ax2 = plt.subplot(2, 1, 2)
signals[['price', 'short_mavg', 'long_mavg']].plot(ax=ax2)

# Buy signals
ax2.plot(signals.loc[signals.positions == 1.0].index,
         signals.short_mavg[signals.positions == 1.0],
         '^', markersize=10, color='g', label='Buy Signal')

# Sell signals
ax2.plot(signals.loc[signals.positions == -1.0].index,
         signals.short_mavg[signals.positions == -1.0],
         'v', markersize=10, color='r', label='Sell Signal')

ax2.set_ylabel('Price ($)')
ax2.set_title(f'{ticker} Price, Moving Averages, and Trading Signals')
ax2.legend()
ax2.grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
