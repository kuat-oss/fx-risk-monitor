"""Historical stress scenarios and hedge-ratio comparison."""

import numpy as np
import pandas as pd

# name: (start, end, short description). Moves are measured from the close of
# the day before `start` to the close of `end`.
SCENARIOS = {
    "2008 financial crisis": ("2008-07-16", "2008-11-20", "Flight to the dollar after Lehman"),
    "Euro debt crisis": ("2009-11-26", "2010-06-07", "Greece and the euro selloff"),
    "Swiss franc unpeg": ("2015-01-15", "2015-01-15", "SNB drops the EUR/CHF floor in one day"),
    "Brexit vote": ("2016-06-24", "2016-06-27", "Sterling after the referendum"),
    "COVID shock": ("2020-03-09", "2020-03-23", "Dash for dollars in March 2020"),
    "2022 dollar surge": ("2022-01-03", "2022-09-27", "Fed hikes, dollar at a 20-year high"),
}


def scenario_table(prices: pd.DataFrame, weights: dict, nav: float) -> pd.DataFrame:
    w = pd.Series(weights)[prices.columns]
    rows = []
    for name, (start, end, desc) in SCENARIOS.items():
        before = prices.loc[: pd.Timestamp(start) - pd.Timedelta(days=1)].iloc[-1]
        after = prices.loc[:end].iloc[-1]
        move = after / before - 1
        fx_return = float((w * move).sum())
        worst = move.idxmin()
        rows.append({
            "scenario": name,
            "window": f"{start} to {end}",
            "what_happened": desc,
            "fund_fx_return": fx_return,
            "pnl_on_current_nav": fx_return * nav,
            "worst_currency": worst,
            "worst_currency_move": float(move[worst]),
        })
    return pd.DataFrame(rows)


def hedge_comparison(port: pd.Series, ratios=(0.0, 0.5, 1.0)) -> pd.DataFrame:
    """Risk of the currency part of returns at different hedge ratios.

    Forward points (the interest-rate difference that sets hedging cost or
    carry) are not in the data, so this compares risk only, not cost.
    """
    rows = []
    for h in ratios:
        r = (1 - h) * port
        growth = (1 + r).cumprod()
        yearly = growth.resample("YE").last().pct_change().dropna()
        rows.append({
            "hedge_ratio": h,
            "annual_volatility": float(r.std() * np.sqrt(252)),
            "worst_calendar_year": float(yearly.min()) if len(yearly) else 0.0,
            "worst_peak_to_trough": float((growth / growth.cummax() - 1).min()),
        })
    return pd.DataFrame(rows)


def rolling_correlation(returns: pd.DataFrame, window: int = 63) -> pd.Series:
    """Average pairwise correlation between the fund's currencies."""
    corr = returns.rolling(window).corr()
    n = returns.shape[1]
    vals = {}
    for date, m in corr.groupby(level=0):
        a = m.to_numpy()
        if np.isnan(a).any():
            continue
        vals[date] = (a.sum() - n) / (n * n - n)
    return pd.Series(vals, name="avg_pairwise_corr")
