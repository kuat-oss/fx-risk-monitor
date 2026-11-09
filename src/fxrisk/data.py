"""Load rates through the SQL layer and the portfolio config."""

from pathlib import Path

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    cfg = yaml.safe_load((path or ROOT / "config.yml").read_text())
    total = sum(cfg["weights"].values())
    if abs(total - 1) > 1e-9:
        raise ValueError(f"portfolio weights must sum to 1, got {total:.4f}")
    return cfg


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"set file_search_path = '{ROOT}'")
    for name in ["01_staging.sql", "02_data_quality.sql"]:
        con.execute((ROOT / "sql" / name).read_text())
    return con


def usd_per_unit(currencies, start: str = "1999-01-04", con=None) -> pd.DataFrame:
    """Wide table: one row per date, one column per currency (USD value of 1 unit).

    Only dates where every currency has a Fed fixing are kept, so returns are
    always measured over the same days for all currencies.
    """
    con = con or connect()
    ccys = ", ".join(f"'{c}'" for c in currencies)
    long = con.sql(f"""
        select rate_date, ccy, usd_per_unit from stg_rates
        where ccy in ({ccys}) and rate_date >= date '{start}'
    """).df()
    wide = long.pivot(index="rate_date", columns="ccy", values="usd_per_unit")
    wide.index = pd.to_datetime(wide.index)
    return wide[list(currencies)].dropna().sort_index()


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()
