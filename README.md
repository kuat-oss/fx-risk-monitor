# FX risk monitor

![ci](https://github.com/kuat-oss/fx-risk-monitor/actions/workflows/ci.yml/badge.svg)

**Daily risk report: [kuat-oss.github.io/fx-risk-monitor](https://kuat-oss.github.io/fx-risk-monitor/)**

A US fund that buys European, Japanese or British stocks also takes on currency risk: if the dollar strengthens, its foreign holdings are worth less in dollars even when the stocks don't move. I built the kind of daily currency-risk report a fund or custody risk team looks at, using real Federal Reserve exchange rates from 1999 to October 2026.

The fund is illustrative: a $1bn international equity fund with a typical developed-markets currency mix (32% EUR, 22% JPY, 14% GBP, 10% CHF and smaller positions, set in [`config.yml`](config.yml)). Everything else is real data.

Tools: SQL (DuckDB), Python (pandas, NumPy, SciPy), pytest, GitHub Actions.

![report](docs/report_top.png)

## Questions

1. How much could the fund lose from currency moves on a bad day, and is today unusual?
2. Can the VaR model be trusted? Does it get breached as often as it should?
3. What would past crises do to today's portfolio?
4. How much risk does hedging remove?

## What I found

**The plain VaR models fail their backtest; filtered historical simulation comes closest to the 1% target.** A 99% VaR should be breached on about 1% of days. I tested three models on every trading day since March 2001, each using only data available the day before:

<!-- backtest:start -->
| Model | Exceptions | Rate | Kupiec p-value | Days in Basel yellow/red zone | Average VaR |
|---|---:|---:|---:|---:|---:|
| EWMA, normal | 96 | 1.49% | 0.000 (fail) | 27% | $10.0M |
| Historical, 250 days | 93 | 1.44% | 0.001 (fail) | 31% | $10.5M |
| Filtered historical simulation | 81 | 1.26% | 0.046 (fail) | 16% | $10.6M |

6,441 trading days tested, Mar 2001 - Dec 2026. This table is rebuilt from the data every week.
<!-- backtest:end -->

Currency returns have fatter tails than a normal distribution, so the EWMA model is too optimistic on bad days. Plain historical VaR reacts too slowly when markets change. Filtered historical simulation keeps the real shape of past returns but scales them to today's volatility. It has the exception rate closest to 1% and spends about half as much time in the Basel yellow zone, for roughly the same average VaR. Its Kupiec p-value sits close to the 5% cut-off, so whether it formally passes can flip with a few weeks of new data: it passed with data to October 2026 and narrowly failed after the November 2026 dollar rally. I treat it as the best of the three, not a finished model.

<!-- latest:start -->
**Latest report (04 Dec 2026).** 1-day 99% VaR is $7.6M (0.76% of NAV), 63% of the $12.0M limit. Expected shortfall is $8.9M. The model was breached 3 times in the last 250 days (Green zone). Volatility over the last 63 days is 4.9% a year, compared with 7.1% on average since 1999. Over the last month the fund's currencies moved -3.1% against the dollar.
<!-- latest:end -->

**Past crises would cost $130-155M on today's portfolio.** Replaying real currency moves:

| Scenario | Fund FX return | P&L on $1bn |
|---|---:|---:|
| 2022 dollar surge (Jan-Sep 2022) | -15.4% | -$153.9M |
| 2008 financial crisis (Jul-Nov 2008) | -15.3% | -$152.7M |
| Euro debt crisis (Nov 2009 - Jun 2010) | -13.1% | -$131.0M |
| COVID shock (Mar 2020) | -6.8% | -$67.8M |
| Brexit vote (Jun 2016) | -2.4% | -$24.0M |
| Swiss franc unpeg (15 Jan 2015) | +0.7% | +$7.0M |

These losses are more than 20 times the daily VaR. VaR describes a normal bad day, not a crisis that builds over months, which is why risk teams look at both. The franc unpeg is a reminder that "stress" depends on positions: a fund holding francs gained when the franc jumped 14% in a day.

**Over 28 years, currency exposure added almost nothing but swung a lot.** The fund's currency return from 1999 to 2026 was -0.8% in total. Along the way it fell 20% (by July 2001) and was up 36% (by August 2011).

**Hedging half the exposure cuts risk in half.** A 50% hedge brings volatility from 7.1% to 3.6%, the worst calendar year from -11.0% to -5.6%, and the worst peak-to-trough fall from -34.3% to -18.5%.

**Diversification across currencies is limited.** The euro, Danish krone, Swiss franc and Swedish krona move closely together. EUR is 32% of the portfolio but usually a third or more of VaR, because the other European currencies add to the same risk.

## What I would recommend

1. **Use filtered historical simulation for the daily VaR, and keep backtesting it.** It is the closest of the three to the 1% target at the same capital cost. Its Kupiec result is borderline, so the next step is to test a fatter-tailed version (for example Student-t innovations) out of sample.
2. **Report VaR and stress results together.** The crisis scenarios are more than 20 times the daily VaR. A limit based only on VaR would miss slow, months-long dollar rallies like 2008 and 2022.
3. **Consider a partial hedge (around 50%)** if the fund's goal is equity exposure rather than currency exposure. It halves currency risk. The cost depends on interest-rate differences, which this project doesn't model.
4. **Treat the European currencies as one risk block** when setting limits, because they move together.

## Data quality

| Check | Result | What I did |
|---|---|---|
| Missing values | 11,136 (US holidays, no fixing) | Dropped. Returns use days where every currency has a fixing. |
| Duplicates, non-positive rates | 0 | |
| Quote convention | The source README says EUR, GBP, AUD and NZD are quoted as USD per unit | The values show all series are already units per USD (e.g. EUR at 0.62 in July 2008 = $1.60). Converted everything to USD per unit. |
| Venezuela | 7,000 rows | Excluded, because redenominations break the series |
| Large one-day moves | 30+ moves over 10% across all currencies | All match real events (CHF unpeg 2015, Asian crisis 1997, Mexico 1994) |
| Worst fund day, 15 Dec 2016 (-2.5%) | | Real. The Fed hiked on the afternoon of 14 Dec, and H.10 rates are fixed at noon in New York, so the whole move landed in one fixing. |

Tests check the quote convention against known rates, that VaR forecasts never use same-day data, that VaR contributions add up to total VaR, and the Basel and Kupiec logic.

## How it works

```
data/raw/fed_h10_daily.csv      Federal Reserve H.10 daily rates
sql/01_staging.sql              currency codes, USD value per unit
sql/02_data_quality.sql         data checks, large-move log
src/fxrisk/data.py              loads and aligns rates, reads config.yml
src/fxrisk/risk.py              portfolio returns, historical / EWMA / filtered historical VaR,
                                expected shortfall, VaR contributions, Kupiec test, Basel zones
src/fxrisk/scenarios.py         stress scenarios, hedge ratios, rolling correlation
src/fxrisk/report.py            builds docs/report/index.html, charts and csv tables
tests/                          pytest
```

To change the fund, edit `config.yml` (weights, NAV, VaR limit, confidence level) and rebuild.

## Run it

```bash
pip install -r requirements.txt
python -m pytest
PYTHONPATH=src python -m fxrisk.report     # writes docs/report/
```

CI runs the tests and rebuilds the report on every push, then checks that the numbers match the committed report. A scheduled workflow (`.github/workflows/refresh.yml`) downloads the latest Fed rates every Monday, rebuilds the report and the numbers in this README, and commits the update if anything changed.

## Data source

Board of Governors of the Federal Reserve System, H.10 Foreign Exchange Rates (noon buying rates in New York), daily, via FRED and the [datasets/exchange-rates](https://github.com/datasets/exchange-rates) mirror (PDDL). Updated weekly; the report shows the latest date.

## Limitations

- The portfolio weights and the VaR limit are assumptions, not a real fund.
- Currency risk only. A real international fund's risk also includes the stocks themselves, and stock and currency moves are correlated.
- Hedging cost and carry are not modeled because forward points (interest-rate differences) aren't in the data.
- H.10 rates are noon New York fixings, so moves after noon show up the next day.

Kuat Otarbayev
