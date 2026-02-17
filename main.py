import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Download stock data
ticker = 'AAPL'
data = yf.download(ticker, period="5y", auto_adjust=True)

# Use adjusted close 
prices = data['Close'].squeeze()  # Ensure it's a Series

# Computer log returns
log_returns = np.log(prices / prices.shift(1)).dropna()

# Compute statistics
mean_daily = log_returns.mean()
vol_daily = log_returns.std()

annual_return = mean_daily * 252
annual_vol = vol_daily * np.sqrt(252)

print(f"Annual Return: {annual_return:.4f}")
print(f"Annual Volatility: {annual_vol:.4f}")

# Plot cumulative returns
cumulative = log_returns.cumsum()

plt.figure()
plt.plot(cumulative)
plt.title(f"Cumulative Log Returns of {ticker}")
plt.show()

# Sharpe Ratio Calculation
risk_free_rate = 0.04 #4% assumed risk-free rate
sharpe_ratio = (annual_return - risk_free_rate) / annual_vol
print(f"Sharpe Ratio: {sharpe_ratio:.4f}")

# Max Drawdown Calculation
cumulative_exp = np.exp(cumulative)  # Convert log returns back to cumulative returns
running_max = cumulative_exp.cummax() # Running maximum of cumulative returns
drawdown = (cumulative_exp - running_max) / running_max
max_drawdown = drawdown.min()
print(f"Max Drawdown: {max_drawdown:.4f}")

plt.figure()
plt.plot(drawdown)
plt.title(f"Drawdown of {ticker}")
plt.show()