"""Portfolio FX risk: VaR, expected shortfall, EWMA covariance, backtesting."""

import numpy as np
import pandas as pd
from scipy import stats


def portfolio_returns(returns: pd.DataFrame, weights: dict) -> pd.Series:
    """Daily FX return of the fund (currency weights rebalanced daily)."""
    w = pd.Series(weights)[returns.columns]
    return (returns * w).sum(axis=1).rename("portfolio")


def historical_var(r: pd.Series, confidence: float = 0.99) -> float:
    """Loss not exceeded on `confidence` share of days, as a positive fraction."""
    return float(-np.quantile(r.dropna(), 1 - confidence))


def historical_es(r: pd.Series, confidence: float = 0.99) -> float:
    """Average loss on the worst (1 - confidence) share of days."""
    r = r.dropna()
    cutoff = np.quantile(r, 1 - confidence)
    return float(-r[r <= cutoff].mean())


def ewma_covariance(returns: pd.DataFrame, lam: float = 0.94, seed_days: int = 60) -> pd.DataFrame:
    """RiskMetrics-style EWMA covariance as of the last row of `returns`."""
    x = returns.to_numpy()
    cov = np.cov(x[:seed_days].T)
    for row in x[seed_days:]:
        cov = lam * cov + (1 - lam) * np.outer(row, row)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def ewma_var(returns: pd.DataFrame, weights: dict, confidence: float = 0.99, lam: float = 0.94) -> dict:
    """Parametric VaR from EWMA covariance, plus each currency's contribution."""
    cov = ewma_covariance(returns, lam)
    w = pd.Series(weights)[returns.columns]
    sigma = float(np.sqrt(w @ cov @ w))
    z = stats.norm.ppf(confidence)
    marginal = cov @ w / sigma
    contribution = w * marginal * z
    return {"sigma": sigma, "var": z * sigma, "contribution": contribution}


def rolling_ewma_sigma(port: pd.Series, lam: float = 0.94, seed_days: int = 60) -> pd.Series:
    """One-day-ahead EWMA volatility forecast for the portfolio return series.

    The value on day t only uses returns up to t-1, so it can be backtested.
    """
    r = port.to_numpy()
    var = np.var(r[:seed_days])
    out = np.full(len(r), np.nan)
    for t in range(seed_days, len(r)):
        out[t] = np.sqrt(var)
        var = lam * var + (1 - lam) * r[t] ** 2
    return pd.Series(out, index=port.index, name="sigma_forecast")


def rolling_historical_var(port: pd.Series, window: int = 250, confidence: float = 0.99) -> pd.Series:
    """Historical VaR for day t from the previous `window` days (t excluded)."""
    q = port.rolling(window).quantile(1 - confidence).shift(1)
    return (-q).rename("hist_var_forecast")


def kupiec_pof(exceptions: int, observations: int, confidence: float = 0.99) -> float:
    """p-value of Kupiec's proportion-of-failures test. Low p = VaR model rejected."""
    p = 1 - confidence
    x, n = exceptions, observations
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        phat = x / n
        lr = -2 * ((n - x) * np.log((1 - p) / (1 - phat)) + x * np.log(p / phat))
    return float(1 - stats.chi2.cdf(lr, df=1))


def basel_zone(exceptions_250: int) -> str:
    """Basel traffic light for a 99% VaR over 250 days."""
    if exceptions_250 <= 4:
        return "Green"
    if exceptions_250 <= 9:
        return "Yellow"
    return "Red"


def backtest(port: pd.Series, var_forecast: pd.Series) -> pd.DataFrame:
    """Daily table of forecast VaR vs actual loss, with exception flags."""
    df = pd.DataFrame({"return": port, "var": var_forecast}).dropna()
    df["exception"] = -df["return"] > df["var"]
    df["exceptions_250d"] = df["exception"].rolling(250).sum()
    return df


def rolling_fhs_var(port: pd.Series, window: int = 500, confidence: float = 0.99,
                    lam: float = 0.94, seed_days: int = 60) -> pd.Series:
    """Filtered historical simulation (Hull & White, 1998).

    Past returns are divided by the volatility at the time, then multiplied by
    today's volatility forecast. This keeps the fat tails of real history but
    reacts to the current market like EWMA does. The value for day t uses data
    up to t-1 only.
    """
    sigma = rolling_ewma_sigma(port, lam, seed_days)
    z = port / sigma
    out = np.full(len(port), np.nan)
    zv, sv = z.to_numpy(), sigma.to_numpy()
    for t in range(seed_days + window, len(port)):
        hist = zv[t - window:t]
        out[t] = -np.quantile(hist, 1 - confidence) * sv[t]
    return pd.Series(out, index=port.index, name="fhs_var_forecast")
