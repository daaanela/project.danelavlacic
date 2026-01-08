## Project Title: Diversification Under Stress: How Market Crises Affect Cross-Asset Correlations

Diversification is meant to reduce portfolio risk by combining assets that do not move
together.

However, during financial crises, correlations between markets often rise sharply, reducing
the benefit of diversification exactly when it is most needed.
This project investigates how asset correlations evolve across calm and crisis periods to test
whether diversification continues to protect investors in times of stress.

I will use daily adjusted close prices (2018–2025) from Yahoo Finance for six assets (may
change):
- GSPC (S&P 500) – market benchmark
- AAPL, MSFT – large-cap technology stocks
- XLE – energy sector ETF
- TLT – long-term Treasury bond ETF
- GLD – gold ETF (safe haven)

The analysis will compute log returns, rolling 30-day volatility, and rolling 60-day correlations
with the S&P 500 using pandas and NumPy.
Market regimes will be labeled as Calm or Stress based on volatility quantiles and S&P 500
drawdowns.
Average correlations for each regime will then be compared, and results visualized with
normalized price trends, volatility and correlation timelines, drawdown charts, and correlation
heatmaps.

The expected outcome is to show, with quantitative and graphical evidence, how correlations
rise during crises, partially confirming the “diversification breakdown” hypothesis.
Outputs will include reproducible code, tables (metrics.cvs, summary_corr.cvs) and clear
visual evidence linking volatility spikes to higher correlations


## Answer from TA: 

- Predict soemthing using ML
- Compate models with temporal validation