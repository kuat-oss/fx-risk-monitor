-- Fed H.10 daily exchange rates (via the datasets/exchange-rates mirror of FRED)
-- run from repo root (relative path)

create or replace view stg_rates as
with raw as (
    select
        "Date"            as rate_date,
        "Country"         as country,
        "Exchange rate"   as units_per_usd
    from read_csv('data/raw/fed_h10_daily.csv', header = true, nullstr = ['', 'NA', 'ND'])
),
codes(country, ccy) as (
    values
        ('Euro', 'EUR'), ('Japan', 'JPY'), ('United Kingdom', 'GBP'), ('Switzerland', 'CHF'),
        ('Australia', 'AUD'), ('Canada', 'CAD'), ('Sweden', 'SEK'), ('Denmark', 'DKK'),
        ('Norway', 'NOK'), ('New Zealand', 'NZD'), ('Hong Kong', 'HKD'), ('Singapore', 'SGD'),
        ('China', 'CNY'), ('India', 'INR'), ('South Korea', 'KRW'), ('Taiwan', 'TWD'),
        ('Thailand', 'THB'), ('Malaysia', 'MYR'), ('Brazil', 'BRL'), ('Mexico', 'MXN'),
        ('South Africa', 'ZAR')
        -- Venezuela left out: several redenominations break the series
)
select
    r.rate_date,
    c.ccy,
    r.units_per_usd,
    -- USD value of one unit of foreign currency. A rise means the currency
    -- strengthened, which is a gain for a USD investor holding it.
    1.0 / r.units_per_usd as usd_per_unit
from raw r
join codes c using (country)
where r.units_per_usd is not null;
