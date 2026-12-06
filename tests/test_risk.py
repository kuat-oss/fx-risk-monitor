import numpy as np
import pandas as pd
import pytest

from fxrisk import risk, scenarios
from fxrisk.data import daily_returns, load_config, usd_per_unit


@pytest.fixture(scope="module")
def market():
    cfg = load_config()
    px = usd_per_unit(list(cfg["weights"]))
    return cfg, px, daily_returns(px)


def test_config_weights_sum_to_one():
    assert sum(load_config()["weights"].values()) == pytest.approx(1.0)


def test_rates_are_units_per_usd(market):
    _, px, _ = market
    # 2008-07-15: euro near its all-time high of about 1.60 USD
    assert px.loc["2008-07-15", "EUR"] == pytest.approx(1.59, abs=0.02)
    # yen: 1 JPY is worth well under a cent
    assert (px["JPY"] < 0.02).all()


def test_no_missing_values_after_alignment(market):
    _, px, rt = market
    assert not px.isna().any().any()
    assert len(rt) == len(px) - 1


def test_historical_var_on_known_sample():
    r = pd.Series(np.linspace(-0.05, 0.05, 101))
    assert risk.historical_var(r, 0.99) == pytest.approx(0.049, abs=1e-3)
    assert risk.historical_es(r, 0.99) >= risk.historical_var(r, 0.99)


def test_ewma_contributions_add_up_to_var(market):
    cfg, _, rt = market
    e = risk.ewma_var(rt, cfg["weights"])
    assert e["contribution"].sum() == pytest.approx(e["var"], rel=1e-9)


def test_forecasts_do_not_use_same_day_data():
    r = pd.Series([0.0] * 100 + [-0.5], index=pd.date_range("2020-01-01", periods=101))
    sigma = risk.rolling_ewma_sigma(r, seed_days=60)
    # the -50% day must not be in its own forecast
    assert sigma.iloc[-1] == pytest.approx(0.0)
    hv = risk.rolling_historical_var(r, window=50)
    assert hv.iloc[-1] == pytest.approx(0.0)


def test_kupiec():
    assert risk.kupiec_pof(10, 1000, 0.99) == pytest.approx(1.0)   # exactly as expected
    assert risk.kupiec_pof(30, 1000, 0.99) < 0.01                    # far too many exceptions


@pytest.mark.parametrize("x,zone", [(0, "Green"), (4, "Green"), (5, "Yellow"), (9, "Yellow"), (10, "Red")])
def test_basel_zone(x, zone):
    assert risk.basel_zone(x) == zone


def test_swiss_franc_unpeg_scenario(market):
    cfg, px, _ = market
    t = scenarios.scenario_table(px, cfg["weights"], cfg["nav_usd"]).set_index("scenario")
    # the franc jumped ~14% against the dollar on 2015-01-15
    move = px.loc["2015-01-15", "CHF"] / px.loc["2015-01-14", "CHF"] - 1
    assert move == pytest.approx(0.139, abs=0.005)
    assert t.loc["Swiss franc unpeg", "fund_fx_return"] > 0


def test_full_hedge_removes_currency_risk(market):
    cfg, _, rt = market
    port = risk.portfolio_returns(rt, cfg["weights"])
    h = scenarios.hedge_comparison(port).set_index("hedge_ratio")
    assert h.loc[1.0, "annual_volatility"] == 0
    assert h.loc[0.5, "annual_volatility"] == pytest.approx(h.loc[0.0, "annual_volatility"] / 2)


def test_readme_block_replacement():
    from fxrisk.report import replace_block
    text = "a\n<!-- x:start -->\nold\n<!-- x:end -->\nb"
    out = replace_block(text, "x", "new")
    assert out == "a\n<!-- x:start -->\nnew\n<!-- x:end -->\nb"
    assert replace_block(out, "x", "new") == out  # running twice changes nothing
