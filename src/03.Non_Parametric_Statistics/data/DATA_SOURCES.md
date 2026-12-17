# Data sources: Non-Parametric Statistics

<!-- resampling_methods -->

## nsw_job_training_experiment_men.csv (topic: resampling_methods)
- **Origin:** National Supported Work Demonstration, male sample used by LaLonde (1986), from Rajeev Dehejia's data page, https://users.nber.org/~rdehejia/nswdata2.html (files `nsw_treated.txt`, `nsw_control.txt`), downloaded 2026-12-16.
- **Author/institution:** experiment by the Manpower Demonstration Research Corporation; data prepared by Robert LaLonde, published by Rajeev Dehejia and Sadek Wahba.
- **License:** "attributable non-commercial use (CC by NC)", as stated on the page, which also asks web pages to link to it and to cite: Dehejia and Wahba (1999), JASA 94(448), 1053-1062; Dehejia and Wahba (2002), Review of Economics and Statistics 84, 151-161; LaLonde (1986), American Economic Review 76, 604-620.
- **Processing:** the two files stacked, columns named, earnings rounded to cents. 722 rows (297 treated, 425 control), no missing values.
- **Columns:** `treated` (1 = assigned to the program, 0 = control); `age_years`; `education_years`; `black`, `hispanic`, `married`, `no_degree` (1 = yes; no_degree = no high school degree); `earnings_1975_usd1982` (before); `earnings_1978_usd1982` (after, the outcome). Earnings in 1982 US dollars per year.

## usd_exchange_rates_daily.csv (shared copy from 05.Time_Series)
- Origin: Federal Reserve Board H.10 via FRED, DEXUSEU https://fred.stlouisfed.org/series/DEXUSEU and DTWEXBGS https://fred.stlouisfed.org/series/DTWEXBGS. Downloaded 2026-12-09.
- Author/institution: Board of Governors of the Federal Reserve System. License: public domain (U.S. government work).
- Columns: `date`; `usd_per_eur` (U.S. dollars per euro, noon buying rate in New York); `broad_dollar_index_jan2006_eq_100` (nominal broad dollar index, Jan 2006 = 100).
- Coverage: 1999-01-04 to 2026-12-04. `usd_per_eur` empty on 283 holidays; broad index empty before 2006-01-02. Drop missing rows before computing returns.

<!-- rank_based_tests -->

## nyc_lga_stl_flights_2023.csv
- **What:** every scheduled flight from New York LaGuardia (LGA) to St. Louis (STL) in 2023, 4,215 rows, one per flight.
- **Origin:** R package `nycflights23` 0.2.0 (Ismay, Couch, Wickham et al.), https://github.com/moderndive/nycflights23, file `data/flights.rda`, filtered by us. Its source is the on-time performance data of the US Bureau of Transportation Statistics, https://www.transtats.bts.gov/.
- **License:** CC0 (package); the underlying data are US government work.
- **Columns:** `date`; `carrier` (AA American, WN Southwest, 9E Endeavor Air, YX Republic Airways); `flight` number; `sched_dep_hhmm` scheduled departure, local time as an integer hhmm (1735 = 17:35); `dep_delay_min`, `arr_delay_min` minutes against the schedule (negative = early, empty if missing); `status` (our label): arrived, cancelled (no departure time), diverted_or_no_arrival_record (left, but no arrival delay).
- **How the route was chosen:** in the full `flights` table of the package, we compared every pair of airlines with at least 200 recorded arrivals on the same route (origin and destination): 309 pairs. For each pair we ran Welch's t-test and the two-sided Mann-Whitney test on `arr_delay`, at the 5% level. Both tests reject in 169 pairs, and in only one of them do they point in opposite directions: American and Southwest from LGA to STL. With a minimum of 100, 300 or 500 arrivals it is still the only one. The full table is not stored with the book.

## maryland_residential_electricity_temperature_monthly.csv
- **What:** monthly residential electricity use and mean temperature in Maryland, January 2015 to December 2024, 120 rows.
- **Origin:** US Energy Information Administration, Form EIA-861M, https://www.eia.gov/electricity/data/eia861m/ (`sales_revenue.xlsx`, sheet Monthly-States, residential, status Final); NOAA National Centers for Environmental Information, Climate at a Glance, statewide average temperature, https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/statewide/time-series. Joined by us.
- **License:** US government works, public domain.
- **Columns:** `year`, `month`, `avg_temp_f` (degrees Fahrenheit), `residential_sales_mwh`, `residential_customers`, `kwh_per_customer_per_day` (our calculation: 1000 * MWh / customers / days in the month).

<!-- comparing_distributions -->

## danish_fire_losses_1980_1990.csv (3.3 Comparing Distributions)
- Origin: dataset `danishuni` of the R package fitdistrplus 1.2-6, https://cran.r-project.org/package=fitdistrplus (file https://raw.githubusercontent.com/cran/fitdistrplus/master/data/danishuni.rda). Downloaded 2026-12-16.
- Author/institution: collected at Copenhagen Reinsurance, supplied by Mette Rytgaard; used in A. J. McNeil, ASTIN Bulletin 27(1), 1997, 117-137, and in Embrechts, Klüppelberg and Mikosch, Modelling Extremal Events (Springer, 1997). Package by M.-L. Delignette-Muller, C. Dutang and others.
- License: GPL (>= 2), the license of the package that distributes it. Redistribution is allowed with this notice. The same data are in the GPL package evir.
- Processing: R dates converted to ISO dates, losses rounded to 6 decimals; no row removed.
- Columns: `date` (day of the fire); `loss_million_dkk_1985` (total loss of the event: building, contents and profits, million Danish kroner at 1985 prices).
- 2,167 rows; 11 are exactly 1. McNeil uses the 2,156 losses strictly above 1. Smaller losses are not in the data (truncation at 1 million).
- Caution: the smallest loss of each year is 1.449 (1980), 1.311 (1981), 1.189 (1982), 1.112 (1983), 1.047 (1984) and 1.000 (1985), and between 1.000 and 1.020 from 1986 to 1990. This looks like a reporting limit of 1 million DKK in current prices, converted later to 1985 prices (our inference from the data, not documented in the source). Only losses above about 1.45 million are comparable across all years. The chapter uses 1.5 million. Each year's losses are round amounts in current kroner times one factor, which can be recovered from the data (value of 1 million current DKK at 1985 prices: 1.464, 1.311, 1.189, 1.112, 1.047, 1.000, 0.964, 0.928, 0.887, 0.847, 0.825 for 1980 to 1990). From 1986 the file is also cut at 1 million DKK of 1985.

## hmda_tx_loan_to_income_counts.csv and hmda_tx_mortgage_applications_sample.csv (3.3 Comparing Distributions)
- Origin: HMDA Data Browser API, https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=TX&years=2018&loan_purposes=1&actions_taken=1,3 (same for 2019 and 2023). Field definitions: https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields . Downloaded 2026-12-16.
- Author/institution: Consumer Financial Protection Bureau / FFIEC. License: U.S. government publication, public access, in the public domain in the U.S. (17 U.S.C. 105). The portal and data.gov show no explicit license tag.
- Processing: first lien, principal residence, site-built, conventional, not for business; income 10 to 2,000 thousand USD, loan up to 5 million USD, debt-to-income reported. The counts file tabulates every remaining application by loan/income rounded to 0.01. The sample file has 10,000 random applications per year (seed 2018). No names, addresses, lenders or demographic fields kept.
- Columns, counts: `loan_to_income_ratio`; `applications_2018`, `applications_2019`, `applications_2023` (number of applications).
- Columns, sample: `application_year`; `applicant_income_kusd` (annual income, thousand USD); `loan_amount_kusd` (thousand USD, published as the midpoint of a 10,000 USD interval); `debt_to_income_pct` (text: bands, and whole percents from 36 to 49); `denied` (1 denied, 0 originated).

<!-- kernel_density_estimation -->

## dol_lca_law_firm_lawyer_salaries_fy2025.csv

- **Origin:** Labor Condition Application (LCA) disclosure data, fiscal year 2025, quarters 1 to 4: https://www.dol.gov/sites/dolgov/files/ETA/oflc/pdfs/LCA_Disclosure_Data_FY2025_Q1.xlsx (and `_Q2`, `_Q3`, `_Q4`), linked from https://www.dol.gov/agencies/eta/foreign-labor/performance
- **Author / institution:** Office of Foreign Labor Certification, Employment and Training Administration, U.S. Department of Labor.
- **License:** Public domain (U.S. government work, 17 U.S.C. § 105). The source page states no separate terms.
- **Rows:** 2,071 applications decided from 2024-10-01 to 2025-09-30. Filters: occupation 23-1011 (lawyers), status Certified or Certified-Withdrawn, full-time, salary stated per year, employer industry NAICS 5411 (legal services), repeated case numbers removed. The main example uses `wage_level == "I"` (607 rows).
- **Columns:**
  - `decision_date`: date of the decision (YYYY-MM-DD)
  - `worksite_state`: state of the workplace
  - `wage_level`: prevailing-wage level of the job, I (entry) to IV; blank in 24 rows
  - `employer_id`: number given by us to each employer name (lightly cleaned), to count repeated employers
  - `salary_usd_per_year`: salary offered (lower end when a range was given), US dollars per year
- **Notes:** Employer names, job titles, cities and case numbers are public at the source but were left out here. Values are as typed by employers; the maximum, 3,500,000, was not checked.

## nhanes_serum_cotinine_adults_2017_2020.csv

- **Origin:** National Health and Nutrition Examination Survey, 2017 to March 2020 pre-pandemic files P_COT, P_SMQ and P_DEMO: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_COT.xpt, https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_SMQ.xpt, https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DEMO.xpt (documentation: same addresses with `.htm`)
- **Author / institution:** National Center for Health Statistics, Centers for Disease Control and Prevention.
- **License:** Public domain (U.S. government work).
- **Rows:** 8,328 adults aged 18 or more with a cotinine measurement.
- **Columns:**
  - `age_years`: age in years (80 means 80 or more)
  - `cigarette_smoking`: from the interview. `never` (fewer than 100 cigarettes in life), `former`, `current` (every day or some days); blank in 4 rows
  - `serum_cotinine_ng_per_mL`: cotinine in blood serum, ng/mL
  - `below_detection_limit`: 1 if below the detection limit of 0.015 ng/mL; the value is then 0.011, the limit divided by the square root of 2
  - `exam_weight`: full sample examination weight of NHANES (`WTMECPRP` in P_DEMO), roughly the number of U.S. residents that the person represents, rounded to 0.1
- **Notes:** Shares computed without `exam_weight` describe the sample. With it they estimate the US adult population. The weights were not adjusted for people without a cotinine measurement.

## sheather_jones_check_sample.csv

- **Origin:** generated by us. The 100 numbers that R gives for `set.seed(672641); rnorm(100)`, obtained by reproducing R's default generator (Mersenne Twister with inversion) in NumPy. The seed is the one used in section 2.4.1 of García-Portugués, *Nonparametric Statistics*, https://egarpor.github.io/NP-UC3M/kde-i.html#kde-i-bwd-plug-in, which prints `bw.SJ(x, method = "dpi")` = 0.5006905 for this sample.
- **Author / institution:** the authors of this book.
- **License:** same as the book (simulated numbers).
- **Rows:** 100.
- **Columns:** `x`: simulated value from a standard normal distribution, no units.
- **Notes:** used only to check our plug-in bandwidth against R's.

<!-- multivariate_density_estimation -->

## oregon_wildfires_jun_sep_2010_2024.csv
- **Origin:** https://doi.org/10.2737/RDS-2013-0009.7, queried on 2026-12-16 from the Forest Service map service https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer (layer 0, STATE='OR', FIRE_YEAR >= 2010)
- **Author:** Short, Karen C. 2026. Spatial wildfire occurrence data for the United States, 1992-2024 [FPA_FOD_20260615]. 7th Edition. Fort Collins, CO: Forest Service Research Data Archive.
- **License:** US Government data; "can be used without additional permissions or fees", with the citation above.
- **Processing:** June to September only; cause "Missing data/not specified/undetermined" removed; identifiers dropped; coordinates rounded to 3 decimals.
- **Columns:** discovery_date; cause (lightning = NWCG "Natural", human = NWCG "Human"); size_acres (final fire size); latitude_deg, longitude_deg (NAD83).

## hydraulic_rig_cycles.csv
- **Origin:** https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems (DOI 10.24432/C5CW21)
- **Author:** N. Helwig, E. Pignanelli, A. Schütze, ZeMA gGmbH, Saarbrücken. Paper: "Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics", I2MTC 2015, doi:10.1109/I2MTC.2015.7151267
- **License:** CC BY 4.0
- **Processing:** mean over the 60 s cycle of sensors TS1, FS1, PS1 and EPS1, joined with the condition labels.
- **Columns:** cycle (order of measurement); cooler_condition_pct (3, 20, 100); valve_condition_pct (73, 80, 90, 100); pump_leakage (0 none, 1 weak, 2 severe); accumulator_pressure_bar (90, 100, 115, 130); not_yet_stable (1 = conditions may not have settled); oil_temperature_c (TS1); flow_l_min (FS1); pressure_bar (PS1); motor_power_w (EPS1).

<!-- kernel_regression -->

## nyfed_treasury_purchases_2020_03_19.csv

- **Origin:** Federal Reserve Bank of New York, Markets Data API, Treasury securities operations, results with details, 19 March 2020: https://markets.newyorkfed.org/api/tsy/all/results/details/search.json?startDate=2020-03-19&endDate=2020-03-19 . Downloaded 2026-12-16.
- **Author / institution:** Federal Reserve Bank of New York.
- **License:** New York Fed Terms of Use (https://www.newyorkfed.org/privacy/termsofuse.html): non-exclusive license to use, copy and distribute, with attribution, modifications labelled, and the same terms passed on. "Content from the New York Fed subject to the Terms of Use at newyorkfed.org."
- **Modified by us:** kept the five outright purchases of nominal coupon securities and the securities with an accepted amount above zero; TIPS and CUSIP codes removed; `years_to_maturity` and `yield_pct` are our calculations, not New York Fed figures.
- **Rows:** 228, one per security, sorted by maturity.
- **Columns:**
  - `operation_date`, `settlement_date`: 2020-03-19 and 2020-03-20
  - `operation_close_et`: closing time of the operation, Eastern Time
  - `coupon_pct`: annual coupon, percent of face value, paid twice a year
  - `maturity_date`
  - `par_accepted_musd`: face value bought, million US dollars
  - `price_per_100`: weighted average accepted (clean) price per 100 of face value
  - `years_to_maturity`: days from settlement to maturity / 365.25
  - `yield_pct`: yield to maturity, percent per year, compounded twice a year, from the clean price plus accrued interest (actual/actual); simple interest in the last coupon period

## la_haute_borne_r80711_hourly_2014_2015.csv

- **Origin:** ENGIE open data, La Haute Borne wind farm (https://opendata-renewables.engie.com), SCADA 2014-2015, through the copy in the OpenOA repository: https://github.com/NatLabRockies/OpenOA/tree/main/examples/data (`la_haute_borne.zip`). Downloaded 2026-12-16.
- **Author / institution:** ENGIE.
- **License:** Licence Ouverte / Open Licence 2.0 (Etalab): reuse and redistribution with attribution.
- **Modified by us:** turbine R80711 only; the record stamped on the hour (one 10-minute average per hour); missing records and repeated timestamps dropped; values rounded.
- **Rows:** 17,441 (8,736 in 2014, 8,705 in 2015).
- **Columns:**
  - `datetime_utc`
  - `wind_speed_m_s`: 10-minute mean wind speed measured on the nacelle
  - `power_kw`: 10-minute mean active power (slightly negative when the turbine consumes)
  - `temperature_c`: outdoor temperature
  - `pitch_deg`: blade pitch; about -1 in normal operation, about 90 when feathered
