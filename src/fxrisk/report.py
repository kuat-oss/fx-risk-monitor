"""Build the daily FX risk report (docs/report/index.html + charts + csv tables).

usage: python -m fxrisk.report
"""

import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from fxrisk import risk, scenarios  # noqa: E402
from fxrisk.data import ROOT, connect, daily_returns, load_config, usd_per_unit  # noqa: E402

OUT = ROOT / "docs" / "report"
BLUE, RED, GREY, ORANGE, GREEN = "#2f6fdb", "#cf4a3f", "#8a8f98", "#e8833a", "#3b9c6e"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def usd(x: float) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e9:
        return f"{sign}${x / 1e9:,.1f}bn"
    if x >= 1e6:
        return f"{sign}${x / 1e6:,.1f}M"
    return f"{sign}${x:,.0f}"


def pct(x: float, d: int = 1) -> str:
    v = round(x * 100, d)
    return f"{v:+.{d}f}%" if v != 0 else f"{0:.{d}f}%"


def table(df: pd.DataFrame, fmt: dict, cls: dict | None = None) -> str:
    cls = cls or {}
    head = "".join(f"<th class='n'>{html.escape(c)}</th>" if c in fmt else f"<th>{html.escape(c)}</th>"
                   for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            text = fmt[c](v) if c in fmt else html.escape(str(v))
            css = cls[c](v) if c in cls else ""
            num = " class='n " + css + "'" if c in fmt else (f" class='{css}'" if css else "")
            cells.append(f"<td{num}>{text}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"



def replace_block(text: str, name: str, body: str) -> str:
    """Replace the text between <!-- name:start --> and <!-- name:end -->."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    i, j = text.index(start) + len(start), text.index(end)
    return text[:i] + "\n" + body.strip() + "\n" + text[j:]


def update_readme(bt_table: pd.DataFrame, latest: dict) -> None:
    """Keep the numbers in README.md in step with the latest report."""
    path = ROOT / "README.md"
    rows = ["| Model | Exceptions | Rate | Kupiec p-value | Days in Basel yellow/red zone | Average VaR |",
            "|---|---:|---:|---:|---:|---:|"]
    for _, r in bt_table.iterrows():
        rows.append(f"| {r['Model']} | {r['Exceptions']:,} | {r['Exception rate']:.2%} | "
                    f"{r['Kupiec p-value']:.3f} ({r['Result'].lower()}) | {r['Days in yellow or red zone']:.0%} | "
                    f"{usd(r['Average VaR'])} |")
    rows.append("")
    rows.append(f"{latest['days']:,} trading days tested, {latest['start']:%b %Y} - {latest['asof']:%b %Y}. "
                "This table is rebuilt from the data every week.")
    latest_md = (
        f"**Latest report ({latest['asof']:%d %b %Y}).** 1-day 99% VaR is {usd(latest['var'])} "
        f"({latest['var'] / latest['nav']:.2%} of NAV), {latest['util']:.0%} of the {usd(latest['limit'])} limit. "
        f"Expected shortfall is {usd(latest['es'])}. The model was breached {latest['exc']} times in the last 250 days "
        f"({latest['zone']} zone). Volatility over the last 63 days is {latest['vol63']:.1%} a year, compared with "
        f"{latest['vol_all']:.1%} on average since 1999. Over the last month the fund's currencies moved "
        f"{latest['month']:+.1%} against the dollar."
    )
    text = path.read_text()
    text = replace_block(text, "backtest", "\n".join(rows))
    text = replace_block(text, "latest", latest_md)
    path.write_text(text)


def build():
    cfg = load_config()
    W, nav, rk = cfg["weights"], cfg["nav_usd"], cfg["risk"]
    conf, limit = rk["var_confidence"], rk["var_limit_usd"]
    OUT.mkdir(exist_ok=True)

    con = connect()
    px = usd_per_unit(list(W), con=con)
    rt = daily_returns(px)
    port = risk.portfolio_returns(rt, W)
    asof = px.index[-1]

    # ---------- VaR models and backtest ----------
    z = stats.norm.ppf(conf)
    forecasts = {
        "EWMA, normal": risk.rolling_ewma_sigma(port, rk["ewma_lambda"]) * z,
        "Historical, 250 days": risk.rolling_historical_var(port, rk["var_window_days"], conf),
        "Filtered historical simulation": risk.rolling_fhs_var(port, 500, conf, rk["ewma_lambda"]),
    }
    start = forecasts["Filtered historical simulation"].dropna().index[0]
    bt_rows, backtests = [], {}
    for name, f in forecasts.items():
        bt = risk.backtest(port, f.loc[start:])
        backtests[name] = bt
        x, n = int(bt["exception"].sum()), len(bt)
        p = risk.kupiec_pof(x, n, conf)
        bt_rows.append({
            "Model": name,
            "Days tested": n,
            "Exceptions": x,
            "Exception rate": x / n,
            "Kupiec p-value": p,
            "Result": "Pass" if p >= 0.05 else "Fail",
            "Days in yellow or red zone": float((bt["exceptions_250d"] >= 5).mean()),
            "Average VaR": float(bt["var"].mean() * nav),
        })
    bt_table = pd.DataFrame(bt_rows)
    main = backtests["Filtered historical simulation"]

    # today's numbers (forecast for the next day uses data through asof)
    fhs_next = risk.rolling_fhs_var(pd.concat([port, pd.Series([0.0], index=[asof + pd.Timedelta(days=1)])]),
                                    500, conf, rk["ewma_lambda"]).iloc[-1]
    var_usd = fhs_next * nav
    es_usd = risk.historical_es(port.iloc[-rk["var_window_days"]:], conf) * nav
    exc_250 = int(main["exceptions_250d"].iloc[-1])
    zone = risk.basel_zone(exc_250)
    vol_63 = float(port.iloc[-63:].std() * np.sqrt(252))
    corr = scenarios.rolling_correlation(rt.iloc[-2000:])
    ew = risk.ewma_var(rt, W, conf, rk["ewma_lambda"])

    # ---------- exposures ----------
    year_end = px.loc[: f"{asof.year - 1}-12-31"].iloc[-1]
    exp = pd.DataFrame({
        "Currency": list(W),
        "Weight": [W[c] for c in W],
        "Exposure": [W[c] * nav for c in W],
        "1 day": (px.iloc[-1] / px.iloc[-2] - 1).values,
        "1 month": (px.iloc[-1] / px.loc[: asof - pd.DateOffset(months=1)].iloc[-1] - 1).values,
        "Year to date": (px.iloc[-1] / year_end - 1).values,
        "Share of VaR": (ew["contribution"] / ew["var"]).values,
    })
    exp.round(6).to_csv(OUT / "exposures.csv", index=False)

    stress = scenarios.scenario_table(px, W, nav)
    stress.round(6).to_csv(OUT / "stress_scenarios.csv", index=False)
    hedge = scenarios.hedge_comparison(port)
    hedge.round(6).to_csv(OUT / "hedge_comparison.csv", index=False)
    bt_table.round(6).to_csv(OUT / "var_backtest.csv", index=False)

    # ---------- charts ----------
    last = main.loc[asof - pd.DateOffset(years=2):]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(last.index, last["return"] * nav, width=1.5, color=GREY, label="Daily FX P&L")
    ax.plot(last.index, -last["var"] * nav, color=BLUE, lw=1.4, label="-VaR 99% (filtered historical)")
    ex = last[last["exception"]]
    ax.scatter(ex.index, ex["return"] * nav, color=RED, s=18, zorder=3, label="Exception")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: usd(v)))
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), frameon=False, ncol=3)
    ax.set_title("Daily P&L vs VaR, last 2 years", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "pnl_vs_var.png")
    plt.close(fig)

    vol = port.rolling(63).std() * np.sqrt(252)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(vol.index, vol, color=BLUE, lw=1.2)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
    for name, (s, e, _) in scenarios.SCENARIOS.items():
        if s != e:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=ORANGE, alpha=0.15, lw=0)
    ax.set_title("Currency volatility of the fund, 63-day rolling (shaded: stress scenarios)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "rolling_vol.png")
    plt.close(fig)

    contrib = exp.set_index("Currency")["Share of VaR"].sort_values()
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.barh(contrib.index, contrib, color=BLUE)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
    ax.set_title("Share of VaR by currency", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "var_contribution.png")
    plt.close(fig)

    # ---------- html ----------
    dq = con.sql("select * from dq_report").df()
    util = var_usd / limit
    worst_day = main["return"].idxmin()
    zone_cls = {"Green": "good", "Yellow": "warn", "Red": "bad"}[zone]
    kpis = [
        ("1-day VaR (99%)", usd(var_usd), f"{var_usd / nav:.2%} of NAV"),
        ("Expected shortfall (99%)", usd(es_usd), "average loss on the worst 1% of days, last 250"),
        ("VaR limit used", f"{util:.0%}", f"limit {usd(limit)}"),
        ("Backtest, last 250 days", f"{exc_250} exceptions", f"<span class='badge {zone_cls}'>{zone} zone</span>"),
        ("Volatility, 63 days", f"{vol_63:.1%}", "annualized"),
        ("Avg correlation, 63 days", f"{corr.iloc[-1]:.2f}", "between the fund's currencies"),
    ]
    kpi_html = "".join(f"<div class='kpi'><div class='l'>{a}</div><div class='v'>{b}</div><div class='d'>{c}</div></div>"
                       for a, b, c in kpis)
    move_cls = lambda v: "pos" if round(v, 3) > 0 else ("neg" if round(v, 3) < 0 else "")  # noqa: E731

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Daily FX Risk Report</title>
<style>
body {{ margin:0; background:#f4f5f7; color:#1f2328; font-family: Inter, -apple-system, Segoe UI, Roboto, sans-serif; line-height:1.45; }}
.wrap {{ max-width:1080px; margin:0 auto; padding:24px 16px 48px; }}
h1 {{ font-size:22px; margin:0; }} h2 {{ font-size:15px; margin:0 0 8px; }}
.sub {{ color:#656d76; font-size:13px; margin:4px 0 0; }}
.kpis {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:18px 0; }}
.kpi, .card {{ background:#fff; border:1px solid #e3e6ea; border-radius:10px; padding:14px; }}
.kpi .l {{ font-size:12px; color:#656d76; }} .kpi .v {{ font-size:22px; font-weight:700; margin:2px 0; }} .kpi .d {{ font-size:12px; color:#656d76; }}
.card {{ margin-bottom:16px; overflow-x:auto; }}
.row {{ display:grid; grid-template-columns:2fr 1fr; gap:16px; }}
img {{ max-width:100%; height:auto; display:block; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; }}
th, td {{ padding:6px 8px; border-bottom:1px solid #e3e6ea; text-align:left; white-space:nowrap; }}
th {{ color:#656d76; font-weight:500; }} td.n, th.n {{ text-align:right; font-variant-numeric:tabular-nums; }}
.pos {{ color:#2e7d4f; }} .neg {{ color:#c23b32; }}
.badge {{ padding:1px 8px; border-radius:999px; font-size:12px; }}
.good {{ background:#dff2e8; }} .warn {{ background:#fbf0d6; }} .bad {{ background:#fbe3e1; }}
.note {{ font-size:13px; color:#3d434b; margin:8px 0 0; }}
footer {{ font-size:12px; color:#656d76; margin-top:20px; }}
@media (max-width:760px) {{ .kpis {{ grid-template-columns:1fr 1fr; }} .row {{ grid-template-columns:1fr; }} }}
</style></head><body><div class="wrap">
<h1>Daily FX risk report: {asof:%d %b %Y}</h1>
<p class="sub">{html.escape(cfg['fund_name'])} · NAV {usd(nav)} · base currency USD · currency risk only (no equity moves)</p>
<div class="kpis">{kpi_html}</div>

<div class="card"><h2>Currency exposures</h2>
{table(exp, {"Weight": lambda v: f"{v:.0%}", "Exposure": usd, "1 day": pct, "1 month": pct,
             "Year to date": pct, "Share of VaR": lambda v: f"{v:.0%}"},
       {"1 day": move_cls, "1 month": move_cls, "Year to date": move_cls})}
<p class="note">Moves are the currency's value in USD: positive means the currency strengthened, which is a gain for the fund.
Share of VaR uses the EWMA covariance, so currencies that move together (EUR, DKK, CHF, SEK) add more risk than their weights alone suggest.</p></div>

<div class="row">
<div class="card"><h2>P&amp;L vs VaR</h2><img src="pnl_vs_var.png" alt="Daily P&L vs VaR"></div>
<div class="card"><h2>Where the risk comes from</h2><img src="var_contribution.png" alt="VaR contribution"></div>
</div>

<div class="card"><h2>VaR model backtest, {start:%b %Y} - {asof:%b %Y}</h2>
{table(bt_table, {"Days tested": lambda v: f"{v:,}", "Exceptions": lambda v: f"{v:,}",
                  "Exception rate": lambda v: f"{v:.2%}", "Kupiec p-value": lambda v: f"{v:.3f}",
                  "Days in yellow or red zone": lambda v: f"{v:.0%}", "Average VaR": usd},
       {"Result": lambda v: "good" if v == "Pass" else "bad"})}
<p class="note">A 99% VaR should be exceeded on about 1% of days. Kupiec's test checks whether the exception rate is consistent with 1%
(p &lt; 0.05 means the model is rejected). The yellow/red zone column uses the Basel traffic light: 5+ exceptions in 250 days.
The worst single day in the test was {worst_day:%d %b %Y} ({usd(main.loc[worst_day, 'return'] * nav)}).</p></div>

<div class="card"><h2>Stress scenarios on today's NAV</h2>
{table(stress[["scenario", "window", "what_happened", "fund_fx_return", "pnl_on_current_nav", "worst_currency", "worst_currency_move"]]
       .rename(columns={"scenario": "Scenario", "window": "Window", "what_happened": "What happened",
                        "fund_fx_return": "Fund FX return", "pnl_on_current_nav": "P&L", "worst_currency": "Worst currency",
                        "worst_currency_move": "Its move"}),
       {"Fund FX return": pct, "P&L": usd, "Its move": pct}, {"Fund FX return": move_cls, "Its move": move_cls})}
<p class="note">Each scenario replays the actual currency moves of that period on today's portfolio.</p></div>

<div class="card"><h2>Hedging: how much risk does each hedge ratio remove?</h2>
{table(hedge.rename(columns={"hedge_ratio": "Hedge ratio", "annual_volatility": "Annual volatility",
                             "worst_calendar_year": "Worst calendar year", "worst_peak_to_trough": "Worst peak to trough"}),
       {"Hedge ratio": lambda v: f"{v:.0%}", "Annual volatility": lambda v: f"{v:.1%}",
        "Worst calendar year": pct, "Worst peak to trough": pct})}
<p class="note">Risk only. The cost or gain from hedging depends on interest-rate differences (forward points), which are not in this data.</p></div>

<div class="card"><h2>Volatility over time</h2><img src="rolling_vol.png" alt="Rolling volatility"></div>

<div class="card"><h2>Data checks</h2>
{table(dq.rename(columns={"check_name": "Check", "result": "Result", "note": "Note"}), {})}</div>

<footer>Data: Federal Reserve H.10 daily exchange rates (via FRED and the datasets/exchange-rates mirror), {px.index[0]:%b %Y} - {asof:%b %Y}.
Portfolio weights and the VaR limit are assumptions for illustration, not an actual fund. By Kuat Otarbayev.</footer>
</div></body></html>"""
    (OUT / "index.html").write_text(page)

    month_ago = px.loc[: asof - pd.DateOffset(months=1)].index[-1]
    update_readme(bt_table, {
        "asof": asof, "start": start, "days": int(bt_table["Days tested"].iloc[0]),
        "var": var_usd, "es": es_usd, "nav": nav, "limit": limit, "util": util,
        "exc": exc_250, "zone": zone, "vol63": vol_63, "vol_all": float(port.std() * np.sqrt(252)),
        "month": float((1 + port.loc[month_ago:].iloc[1:]).prod() - 1),
    })
    print(f"report for {asof:%Y-%m-%d}: VaR {usd(var_usd)}, ES {usd(es_usd)}, {exc_250} exceptions ({zone})")


if __name__ == "__main__":
    build()
