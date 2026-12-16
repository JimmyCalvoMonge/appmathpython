# Data sources: Probability

Every dataset used in this section, with its origin, license and column meanings.

# Used in Conditional Probability

## screening_test_accuracy.csv

- **Origin:** published summary figures, transcribed by hand from
  - C. D. Lehman et al., "National Performance Benchmarks for Modern Screening Digital Mammography: Update from the Breast Cancer Surveillance Consortium", Radiology 283(1):49-58 (2017), https://pubmed.ncbi.nlm.nih.gov/27918707/ (open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC5375631/)
  - J. Dinnes et al., "Rapid, point-of-care antigen tests for diagnosis of SARS-CoV-2 infection", Cochrane Database of Systematic Reviews 2025, Issue 11, CD013705 (published 28 Nov 2025), https://www.cochrane.org/CD013705
- **Author / institution:** Breast Cancer Surveillance Consortium (NCI-funded); Cochrane COVID-19 Diagnostic Test Accuracy Group.
- **License:** facts (published summary statistics), not copyrightable; cite the papers.
- **Columns:**
  - `test`, `population`, `source`: what was tested, on whom, and the citation
  - `sensitivity_pct`, `sensitivity_ci_low_pct`, `sensitivity_ci_high_pct`: P(test positive | condition), percent, with 95% CI
  - `specificity_pct`, `specificity_ci_low_pct`, `specificity_ci_high_pct`: P(test negative | no condition), percent, with 95% CI (blank when not given on the summary page)
  - `rate_per_1000`: a rate per 1000 people, described in `rate_note` (cancer detection rate per 1000 screens for mammography, illustrative prevalence for the antigen rows)
  - `rate_note`: what that rate is and where it comes from

## us_life_table_2022.csv
- Origin: National Center for Health Statistics (CDC), "United States Life Tables, 2022", Arias E, Xu JQ, Kochanek KD, National Vital Statistics Reports 74(2), 2025, doi:10.15620/cdc/174575. Excel tables 1-3: https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR/74-02/Table01.xlsx (Table02 males, Table03 females).
- License: US federal government work, public domain.
- Columns: age_years (0-100; 100 means "100 and over"); sex (total, male, female); prob_death_qx (probability that a person alive at exact age x dies before age x+1; equals 1 at age 100); survivors_lx_per_100000 (number alive at exact age x out of 100,000 born); life_expectancy_years (remaining life expectancy at age x).
- Reference values: life expectancy at birth 77.457 (total), 74.808 (male), 80.201 (female) years; male q40 = 0.0033621, male q65 = 0.0176524.

## nyc_central_park_daily_2015_2024.csv
- Origin: NOAA National Centers for Environmental Information, GHCN-Daily, station USW00094728 (New York Central Park), via https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&stations=USW00094728&startDate=2015-01-01&endDate=2024-12-31&dataTypes=TMAX,TMIN,PRCP&units=metric
- License: US federal government data, public domain.
- Columns: date (YYYY-MM-DD); tmax_c (daily maximum temperature, deg C); tmin_c (daily minimum temperature, deg C); precip_mm (daily precipitation, mm). 3,653 days, no missing values.

## us_births_by_calendar_day_2000_2014.csv
- Origin: FiveThirtyEight `births/US_births_2000-2014_SSA.csv` (Social Security Administration counts), https://github.com/fivethirtyeight/data/tree/master/births, aggregated by calendar day. Same raw source as the Statistics section's daily births file.
- License: CC BY 4.0.
- Columns: month; day_of_month; total_births; years_observed (15; 4 for Feb 29); share_of_births.
- Reference values: P(shared birthday, n = 23) is 0.507297 for uniform birthdays and about 0.5071 with these frequencies (200,000 simulations, seed 0).

## storm_events_property_damage_2023.csv
- Origin: NOAA National Centers for Environmental Information, Storm Events Database, 2023 event details, https://www.ncei.noaa.gov/stormevents/ ; events with property damage above zero (13,664 rows).
- License: US federal government data, public domain.
- Columns: event_id; date; state; event_type; property_damage_usd (National Weather Service estimate, nominal dollars; not insured losses).

# Used in Probability Distributions

## nyc311_blocked_driveway_oct2025.csv

- **Origin:** NYC Open Data, "311 Service Requests from 2020 to Present" (dataset id erm2-nwe9), https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9 . Pulled with the Socrata API: `complaint_type='Blocked Driveway'`, created between 2025-10-01 and 2025-11-01 (15,481 requests).
- **Author / institution:** City of New York, 311 / Office of Technology and Innovation.
- **License:** NYC Open Data terms of use (free to use without restriction; https://opendata.cityofnewyork.us/overview/#termsofuse ).
- **Columns:**
  - `created_datetime_local`: time the request was created, New York local time, one-second resolution
  - `borough`: borough of the incident (may be `Unspecified`)

## backblaze_daily_failures_by_model_q4_2025.csv

- **Origin:** Backblaze Drive Stats, raw daily snapshots `data_Q4_2025.zip` (https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), aggregated by us: one row per day and drive model, for the 25 models with on average at least 1,000 drives in service (908 of the quarter's 945 failure records).
- **Author / institution:** Backblaze, Inc.
- **License:** Backblaze Drive Stats terms: free to use, cite Backblaze as the source, user is responsible for use, the data itself may not be sold.
- **Columns:**
  - `date`: day of the snapshot (2025-10-01 to 2025-12-31)
  - `model`: drive model string
  - `drives_in_service`: number of drives of that model reporting that day
  - `failures`: number of those drives recorded as failed that day (failure flag = 1 on the drive's last day)

## backblaze_failed_drives_q4_2025.csv

- **Origin:** same zip as above; every row with failure = 1 (945 drives, all models).
- **Author / institution:** Backblaze, Inc.
- **License:** Backblaze Drive Stats terms (see above).
- **Columns:**
  - `date`: day the drive was recorded as failed
  - `serial_number`, `model`: drive identity
  - `power_on_hours`: SMART attribute 9 raw value, hours the drive had been powered on at failure (blank for 19 drives that do not report it)
  - `capacity_TB`: capacity in terabytes (decimal)

## nist_heat_flow_meter_calibration.csv

- **Origin:** NIST/SEMATECH e-Handbook of Statistical Methods, case study 1.4.2.8 "Heat Flow Meter 1", file ZARR13.DAT, https://www.itl.nist.gov/div898/handbook/eda/section4/eda428.htm
- **Author / institution:** Bob Zarr, NIST, January 1990.
- **License:** US Government work, public domain.
- **Columns:**
  - `run_order`: observation order (0 to 194)
  - `calibration_factor`: computed calibration factor of the heat flow meter (dimensionless, as published)
- **Reference results (NIST):** n = 195, mean 9.261460, median 9.261952, standard deviation 0.022789; Anderson-Darling test does not reject normality at 5%.

## prussian_horse_kicks.csv

- **Origin:** L. von Bortkiewicz, *Das Gesetz der kleinen Zahlen*, Teubner, Leipzig, 1898; machine-readable copy from the R package pscl (`prussian`), via Rdatasets https://vincentarelbundock.github.io/Rdatasets/csv/pscl/prussian.csv
- **Author / institution:** Ladislaus von Bortkiewicz (Prussian army records).
- **License:** public domain (1898 data).
- **Columns:**
  - `year`: 1875 to 1894
  - `corps`: Prussian army corps (G = Guard, I to XV; 14 corps)
  - `deaths`: soldiers killed by a horse kick in that corps that year
- **Reference results:** all 280 corps-years: 196 deaths, mean 0.70, frequencies 0:144, 1:91, 2:32, 3:11, 4:2. The classic 10-corps subset (dropping G, I, VI, XI, as in Fisher 1925): 200 corps-years, mean 0.61, frequencies 0:109, 1:65, 2:22, 3:3, 4:1.
