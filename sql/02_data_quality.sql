create or replace view dq_report as
with raw as (
    select "Date" as d, "Country" as country, "Exchange rate" as v
    from read_csv('data/raw/fed_h10_daily.csv', header = true, nullstr = ['', 'NA', 'ND'])
)
select 'Raw rows' as check_name, count(*)::varchar as result,
       'all countries, 1971 onward' as note
from raw
union all
select 'Missing values (holidays, no fixing)', count(*) filter (where v is null)::varchar,
       'dropped; the risk engine uses days where the Fed published rates'
from raw
union all
select 'Duplicate date + country rows', (count(*) - count(distinct (d, country)))::varchar, 'expect 0'
from raw
union all
select 'Non-positive rates', count(*) filter (where v <= 0)::varchar, 'expect 0'
from raw
union all
select 'Venezuela rows excluded', count(*) filter (where country = 'Venezuela')::varchar,
       'currency redenominated in 2008, 2018 and 2021'
from raw
union all
select 'Quote convention', 'all units per USD',
       'the source README says EUR, GBP, AUD, NZD are USD per unit; values show they were already inverted'
union all
select 'Last date', max(d)::varchar, ''
from raw;

-- one-day moves over 10% in the currencies the fund holds
create or replace view dq_large_moves as
select ccy, rate_date, usd_per_unit, prev, usd_per_unit / prev - 1 as move
from (
    select ccy, rate_date, usd_per_unit,
           lag(usd_per_unit) over (partition by ccy order by rate_date) as prev
    from stg_rates
)
where abs(usd_per_unit / prev - 1) > 0.10
order by abs(usd_per_unit / prev - 1) desc;
