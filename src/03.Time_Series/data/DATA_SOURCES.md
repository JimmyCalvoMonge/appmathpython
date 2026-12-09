
## us_gasoline_weekly.csv
- **Origin:** U.S. Energy Information Administration (EIA), "U.S. Regular All Formulations Retail Gasoline Prices", weekly (series EMM_EPMR_PTE_NUS_DPG), https://www.eia.gov/petroleum/gasdiesel/ ; downloaded via FRED mirror series GASREGW, https://fred.stlouisfed.org/series/GASREGW (2026-12-09).
- **Author/institution:** U.S. EIA (Department of Energy).
- **License:** U.S. government work, public domain (https://www.eia.gov/about/copyrights_reuse.php); cite EIA as source.
- **Columns:** `week_date` (Monday of survey week, YYYY-MM-DD); `price_usd_per_gallon` (national average retail price, regular gasoline, all formulations, US dollars per gallon incl. taxes).
- **Coverage:** 1990-08-20 to 2026-12-07, 1889 rows; 6 weeks absent in the early 1990s (gaps on a W-MON grid).

## mauna_loa_co2_monthly.csv
- Origin: https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv (downloaded 2026-12-09; March 1958 to October 2026, 824 months)
- Author: NOAA Global Monitoring Laboratory (Dr. Xin Lan et al.) and Scripps Institution of Oceanography (Dr. Ralph Keeling).
- License: US Government work, public domain. NOAA asks users to cite the data and the GML trends page.
- Columns: `date` (YYYY-MM), `decimal_year` (mid-month, years), `co2_ppm` (monthly mean CO2 mole fraction in dry air, ppm, X2019 scale; months without daily data are interpolated by NOAA), `co2_deseasonalized_ppm` (NOAA's seasonally corrected value, ppm), `days_measured` (days with valid data in the month; empty before 1974 when not reported).
- Note: Dec 2022 to Jul 4 2023 come from Maunakea (eruption of Mauna Loa cut power).

## mauna_loa_co2_annual_growth.csv
- Origin: https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_gr_mlo.csv
- Author / license: as above (NOAA GML, public domain).
- Columns: `year`, `growth_ppm_per_year` (December-to-January-based annual increase, ppm/yr), `uncertainty_ppm_per_year`.

## us_ecommerce_share_quarterly.csv
- Origin: https://fred.stlouisfed.org/series/ECOMPCTSA (series ECOMPCTSA), source US Census Bureau, Quarterly Retail E-Commerce Sales.
- License: US Census Bureau data, public domain (FRED redistributes it without copyright restrictions for this series).
- Columns: `quarter_start` (first day of quarter), `ecommerce_share_pct` (e-commerce sales as % of total retail sales, seasonally adjusted). 1999Q4 to 2026Q3, 108 quarters.

## us_initial_claims_weekly.csv
- Origin: FRED series ICSA, https://fred.stlouisfed.org/series/ICSA (source: U.S. Employment and Training Administration, Department of Labor).
- License: DOL data, US federal government work, public domain (cite FRED/DOL).
- Columns: `week_ending` (Saturday ending the week), `initial_claims` (initial unemployment insurance claims, persons, seasonally adjusted). 1967-01-07 to 2026-11-28 at download (2026-12-09).

## ercot_daily_load_2023_2025.csv (topic: forecasting)
- **Origin:** U.S. Energy Information Administration, Hourly Electric Grid Monitor (Form EIA-930), six-month balance files `https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_<YEAR>_<Jan_Jun|Jul_Dec>.csv`, 2023 to 2025, balancing authority `ERCO` (ERCOT, Texas).
- **Author:** U.S. EIA. **License:** public domain (U.S. government work).
- **Processing:** hourly rows grouped by local operating day (hour ending 1 to 24); days with fewer than 23 valid hours dropped (only Dec 4 to 6, 2025, so the file stops at 2025-11-30). DST days have 23 or 25 hours. 1,065 days, 2023-01-01 to 2025-11-30, no gaps.
- **Columns:** `date` (local day); `demand_mwh` (sum of hourly demand, MWh); `dayahead_forecast_mwh` (sum of ERCOT's hourly day-ahead demand forecast reported to EIA, MWh); `peak_demand_mw` (max hourly demand, MW); `dayahead_forecast_peak_mw` (max hourly day-ahead forecast, MW).

## us_grocery_sales_monthly.csv (topic: forecasting)
- **Origin:** U.S. Census Bureau, Monthly Retail Trade Survey, series "Retail Sales: Grocery Stores (NAICS 4451)", not seasonally adjusted, via FRED `https://fred.stlouisfed.org/series/MRTSSM4451USN`.
- **Author:** U.S. Census Bureau. **License:** public domain (U.S. government work).
- **Columns:** `month` (first day of month); `sales_millions_usd` (monthly sales, millions of US dollars, nominal, not seasonally adjusted). 1992-01 to 2026-09; recent months are preliminary and get revised.

## nyc_east_river_bridges_bike_counts_daily.csv (topic: seasonal_decomposition)
- Origin: NYC Open Data, "Bicycle Counts" (NYC DOT automated counters), https://data.cityofnewyork.us/Transportation/Bicycle-Counts/uczf-rk3c ; counter names from "Bicycle Counters" https://data.cityofnewyork.us/resource/smn3-rzf9 . Aggregated from 15-minute counts with the Socrata API (sum per counter per day), downloaded 2026-12-09.
- Author/institution: New York City Department of Transportation.
- License: NYC Open Data, free public use under the NYC Open Data Terms of Use (https://www.nyc.gov/home/terms-of-use.page); no restrictions on reuse, cite NYC DOT.
- Coverage: 2012-08-31 to 2025-12-31, one row per day.
- Columns: `date` (YYYY-MM-DD); bicycles counted per day (both directions) on `manhattan_bridge_bikes` (counter 100062893), `williamsburg_bridge_bikes` (100009427), `queensboro_bridge_bikes` (100009428, Ed Koch Queensboro shared path), `brooklyn_bridge_promenade_bikes` (100010022, old shared walkway path), `brooklyn_bridge_roadway_lane_bikes` (300020241, protected roadway lane opened 2021-09-14).
- Cleaning: days with fewer than 96 fifteen-minute records (partial days, outages) set to empty. Nothing else changed.

- **Known gaps:** no rows for 329 days before 2013-12-03 (the Williamsburg counter starts 2013-12-04); the Brooklyn Bridge promenade counter reports exactly 0 every day from 2014-09-14 to 2014-12-01 (an outage, not real zeros); the roadway lane counter's first complete day is 2021-09-15.

## us_retail_sales_sa_vs_nsa_monthly.csv (topic: seasonal_decomposition)
- Origin: U.S. Census Bureau, Monthly Retail Trade Survey (MARTS), "Retail sales, total (excluding food services)", via FRED series RSXFSN (not seasonally adjusted) and RSXFS (seasonally adjusted), https://fred.stlouisfed.org/series/RSXFSN , https://fred.stlouisfed.org/series/RSXFS ; Census source https://www.census.gov/retail/index.html . Downloaded 2026-12-09.
- Author/institution: U.S. Census Bureau.
- License: U.S. government work, public domain.
- Coverage: 1992-01 to 2026-10 (418 months). Recent months are revised by Census.
- Columns: `month` (first day of month), `retail_sales_nsa_musd` (millions of US dollars, not seasonally adjusted), `retail_sales_sa_musd` (millions of US dollars, seasonally adjusted by Census with X-13ARIMA-SEATS, also adjusted for holiday and trading-day differences).
