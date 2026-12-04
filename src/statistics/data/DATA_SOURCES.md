# Data sources: General Statistics

Every dataset used in this section, with its origin, license and column meanings.

# Used in Descriptive Statistics

## michelson_1879.csv

- **Origin:** A. A. Michelson, "Experimental Determination of the Velocity of Light Made at the U.S. Naval Academy, Annapolis", Astronomical Papers of the American Ephemeris and Nautical Almanac, vol. 1, pp. 109-145 (1880; volume dated 1882). Table of observations transcribed from the Project Gutenberg edition, eBook #11753: https://www.gutenberg.org/ebooks/11753
- **Author / institution:** Albert A. Michelson, U.S. Naval Academy; published by the Nautical Almanac Office, U.S. Navy.
- **License:** Public domain (19th-century U.S. government publication).
- **Rows:** 100 sets of observations, 5 June to 2 July 1879, in the order of the original table. Each value is the mean of 10 micrometer readings, converted to a speed.
- **Columns:**
  - `expt`: block 1-5 of 20 consecutive sets (the grouping used by Stigler 1977 and by R's `morley`; not Michelson's own grouping)
  - `run`: position 1-20 within the block
  - `date`: observing date (YYYY-MM-DD)
  - `time_of_day`: `AM` / `PM` from Michelson's remarks, blank if not stated
  - `image_quality`: distinctness of the image, 3 = good, 2 = fair, 1 = poor
  - `temperature_F`: air temperature, degrees Fahrenheit
  - `mirror_rev_per_s`: rotation rate of the revolving mirror, revolutions per second
  - `radius_ft`: distance from revolving mirror to micrometer cross-hair, feet
  - `speed_in_air_km_per_s`: velocity of light in air, km/s, before Michelson's +12 temperature and +80 vacuum corrections
  - `remarks`: Michelson's remarks (A.M./P.M. moved to `time_of_day`)
- **Notes:** `speed_in_air_km_per_s - 299000` equals R's `datasets::morley$Speed`. The remark "Frame inclined at various angles" is kept only on the 9 June rows, following Michelson's grouping table "Frame inclined (5) 299960".

## pm25_sensor_vs_reference_forsyth_nc.csv

- **Origin:** U.S. EPA dataset "Dataset Development and Application of a United States wide correction for PM2.5 data collected with the PurpleAir sensor", https://doi.org/10.23719/1522388 (file `Full24hrdataset.csv` in https://pasteur.epa.gov/uploads/10.23719/1522388/Data_DevelopmentUSPAcorrection_210408.zip). Supports Barkjohn, Gantt & Clements, Atmos. Meas. Tech. 14, 4617–4637 (2021), https://doi.org/10.5194/amt-14-4617-2021
- **Author / institution:** Karoline K. Barkjohn, Brett Gantt, Andrea L. Clements, U.S. Environmental Protection Agency. Sensor operated by Clean Air Carolina; reference monitor at AQS site 37-067-0022 (Hattie Avenue, Winston-Salem, Forsyth County, NC).
- **License:** Public domain (U.S. government work, 17 U.S.C. § 105; EPA ScienceHub license).
- **Rows:** 517 daily (24-h) averages, 2018-03-25 to 2019-10-24, sensor "NC4", continuous FEM reference only (Teledyne T640X); FRM filter days omitted.
- **Columns:**
  - `date`: day (YYYY-MM-DD)
  - `reference_pm25_ug_m3`: FEM reference PM2.5, µg/m³
  - `purpleair_pm25_ug_m3`: PurpleAir PM2.5 (cf_1, mean of channels A and B), uncorrected, µg/m³
  - `purpleair_rh_pct`: relative humidity from the PurpleAir's internal sensor, %
  - `purpleair_temp_C`: temperature from the PurpleAir's internal sensor, °C
- **Notes:** Values rounded to 3 decimals (RH, temperature to 1). EPA's U.S.-wide correction: 0.524·`purpleair_pm25_ug_m3` − 0.0862·`purpleair_rh_pct` + 5.75.

## pm25_sensor_vs_reference_us.csv

- **Origin:** as above (`Full24hrdataset.csv`).
- **Author / institution:** Barkjohn, Gantt & Clements, U.S. EPA; data contributed by state, local and tribal air agencies and sensor owners.
- **License:** Public domain (U.S. government work, 17 U.S.C. § 105; EPA ScienceHub license).
- **Rows:** 9,707 sensor-days, 49 PurpleAir sensors at regulatory sites in 15 states, 2017-09-30 to 2020-01-13.
- **Columns:**
  - `site_id`: sensor ID used in the paper (first two letters = state)
  - `state`: two-letter state code
  - `region`: region as defined in the paper (North, West, Central Southwest, Southeast, Alaska)
  - `date`: day (YYYY-MM-DD)
  - `reference_pm25_ug_m3`: FRM/FEM reference PM2.5, µg/m³, averaged over the reference monitors operating that day
  - `n_reference_monitors`: number of reference measurements averaged (1–4)
  - `purpleair_pm25_ug_m3`: PurpleAir PM2.5 (cf_1, A/B mean), uncorrected, µg/m³
  - `purpleair_rh_pct`: PurpleAir relative humidity, %
- **Notes:** The raw file has one row per sensor-day-reference monitor (12,430 rows); sensor-days with several reference monitors were collapsed by averaging the reference. The Delaware sensor in the paper is not in the public file.

## purpleair_ab_channels.csv

- **Origin:** as above (file `Fig1.csv`, data behind Fig. 1 of the paper).
- **Author / institution:** Barkjohn, Gantt & Clements, U.S. EPA.
- **License:** Public domain (U.S. government work, 17 U.S.C. § 105; EPA ScienceHub license).
- **Rows:** 20,721 daily averages from 53 PurpleAir sensors, before quality control.
- **Columns:**
  - `sensor_id`: sensor ID used in the paper
  - `channel_a_pm25_ug_m3`: channel A PM2.5 (cf_1), µg/m³
  - `channel_b_pm25_ug_m3`: channel B PM2.5 (cf_1), µg/m³
  - `flagged_by_epa`: True if EPA removed the day because A and B differed by more than 5 µg/m³ and 61%

# Used in Inferential Statistics

## nhanes_2021_2023_adults.csv
- Origin: National Health and Nutrition Examination Survey (NHANES), August 2021–August 2023 cycle, public-use files DEMO_L.xpt, BMX_L.xpt and BPXO_L.xpt from https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/ (documentation: DEMO_L.htm, BMX_L.htm, BPXO_L.htm at the same address). Merged on SEQN; adults aged 20+ (RIDAGEYR >= 20) examined in the mobile examination center (RIDSTATR == 2) with a standing height or a systolic blood pressure reading. No other exclusions (same analytic sample as Table 7 of Fryar et al. 2025).
- Author / institution: Centers for Disease Control and Prevention, National Center for Health Statistics.
- License: public domain (U.S. federal government work; NCHS asks for citation of the source).
- Columns:
  - seqn: NHANES respondent sequence number
  - sex: male / female (RIAGENDR)
  - age_years: age in years at screening (RIDAGEYR); 80 means 80 or older
  - height_cm: standing height in cm, to 0.1 cm (BMXHT)
  - systolic_bp_mmHg: mean of up to three oscillometric systolic readings in mmHg (BPXOSY1–BPXOSY3)
  - exam_weight: full-sample 2-year MEC exam weight (WTMEC2YR), the number of US residents the participant represents
  - stratum: masked variance pseudo-stratum (SDMVSTRA)
  - psu: masked variance pseudo-PSU (SDMVPSU)
- Published reference: Fryar CD et al. Anthropometric reference data for children and adults: United States, August 2021–August 2023. Vital Health Stat 3(50), 2025, Table 7: mean height men 20+ 175.1 cm (SE 0.3, n = 2,690), women 20+ 161.2 cm (SE 0.2, n = 3,307); weighted with WTMEC2YR, SE by Taylor series linearization.

## nist_ceramic_strength.csv
- Origin: NIST/SEMATECH e-Handbook of Statistical Methods, case study 1.4.2.10 "Ceramic Strength", data file JAHANMI2.DAT, https://www.itl.nist.gov/div898/handbook/datasets/JAHANMI2.DAT (case study: https://www.itl.nist.gov/div898/handbook/eda/section4/eda42a.htm). Collected by Said Jahanmir, NIST Ceramics Division, 1996, NIST/industry ceramic machining consortium; experiment designed by Lisa Gill and James Filliben (NIST Statistical Engineering Division). Longitudinally ground bars only (480 of 960 runs); selected columns kept.
- Author / institution: National Institute of Standards and Technology (NIST).
- License: public domain (U.S. federal government work, not subject to copyright in the United States).
- Columns:
  - run_id: observation id in the full 960-run study
  - lab: lab number 1–8
  - bar_id: bar number within lab, 1–30
  - batch: bar batch, 1 or 2
  - table_speed_coded: grinding table speed, coded -1/+1
  - down_feed_coded: down feed rate, coded -1/+1
  - wheel_grit_coded: grinding wheel grit size, coded -1/+1
  - strength_MPa: flexural strength of the ceramic bar; NIST states no unit, MPa inferred from the values and from NIST SP 996 on the same material class
- Published reference: batch 1 n = 240, mean 688.9987, sd 65.5491; batch 2 n = 240, mean 611.1559, sd 61.8543 (NIST e-Handbook 1.4.2.10.3).

# Used in Hypothesis Testing

## cushny_peebles_sleep.csv
- Origin: HistData R package, datasets `CushnyPeebles` and `CushnyPeeblesN`, via Rdatasets: https://vincentarelbundock.github.io/Rdatasets/csv/HistData/CushnyPeebles.csv and https://vincentarelbundock.github.io/Rdatasets/csv/HistData/CushnyPeeblesN.csv (transcription credited to Stephen Senn).
- Original publication: Cushny, A. R. & Peebles, A. R. (1905). The action of optical isomers. II. Hyoscines. Journal of Physiology 32, 501-510. Trial run at the Michigan Asylum for the Insane, Kalamazoo. Checked against Senn & Richardson (1994), Statistics in Medicine 13, 785-803, Table II.
- License: public domain (factual data from a 1905 publication).
- Columns: patient (1-11); control_sleep_hours, l_hyoscyamine_sleep_hours, l_hyoscine_sleep_hours, dl_hyoscine_sleep_hours (mean hours of sleep per night under no drug, 0.6 mg L-hyoscyamine, 0.6 mg L-hyoscine, 0.6 mg racemic DL-hyoscine hydrobromide; control is empty for patient 11); control_nights, l_hyoscyamine_nights, l_hyoscine_nights, dl_hyoscine_nights (number of nights averaged in each cell).
- Note: Student (1908) used patients 1-10, columns L-hyoscyamine and L-hyoscine minus control, and mislabelled them as dextro- and laevo-hyoscyamine.

## mendel_pea_f2_counts.csv
- Origin: Mendel, G. (1866). Versuche über Pflanzen-Hybriden. English translation (Royal Horticultural Society), Harvard University Press, 1925, pp. 321-323: https://archive.org/details/experimentsinpla00mend
- Author: Gregor Mendel.
- License: public domain.
- Columns: experiment (1-7); trait; dominant_form; recessive_form; dominant_count and recessive_count (numbers of second-generation seeds, for experiments 1-2, or plants, for experiments 3-7); mendel_reported_ratio (dominant:recessive ratio as printed by Mendel).

## pfizer_bnt162b2_2020_efficacy.csv
- Origin: Polack, F. P. et al. (2020). Safety and Efficacy of the BNT162b2 mRNA Covid-19 Vaccine. New England Journal of Medicine 383, 2603-2615. doi:10.1056/NEJMoa2034577. Table 2 (efficacy at least 7 days after dose 2). Full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC7745181/
- Institution: trial C4591001 (NCT04368728), sponsored by BioNTech and Pfizer.
- License: factual counts transcribed from a published table (not subject to copyright). Cite the article.
- Columns: population (no_prior_infection = primary efficacy population without evidence of prior SARS-CoV-2 infection; with_or_without_prior_infection); arm (BNT162b2, placebo); evaluable_n (participants in the evaluable efficacy population); at_risk_n (participants at risk for the end point); surveillance_time_1000_person_years (total follow-up from 7 days after dose 2, in thousands of person-years); covid19_cases (confirmed Covid-19 cases with onset at least 7 days after dose 2).

## salk_polio_1954_placebo_trial.csv
- Origin: Francis, T. Jr. et al. (1955). Evaluation of the 1954 Poliomyelitis Vaccine Field Trial, Table 3 (placebo-control areas). Transcription: https://unl-statistics.github.io/stat349/instructions/methods-papers/1954FieldTrial.html ; cross-checked with https://www.randomservices.org/random/data/Polio.html
- Institution: Poliomyelitis Vaccine Evaluation Center, University of Michigan; trial sponsored by the National Foundation for Infantile Paralysis.
- License: factual data from a published report, not subject to copyright.
- Columns: group (vaccinated, placebo, not_inoculated = parents refused, incomplete_vaccinations); children_n (number of children); polio_cases (all confirmed poliomyelitis cases); paralytic_cases; nonparalytic_cases.

## us_births_2000_2014_ssa_daily.csv
- Origin: FiveThirtyEight, data behind "Some People Are Too Superstitious To Have A Baby On Friday The 13th" (Carl Bialik, 2016): https://github.com/fivethirtyeight/data/tree/master/births (file US_births_2000-2014_SSA.csv). Underlying data: US Social Security Administration.
- Author: FiveThirtyEight.
- License: CC BY 4.0.
- Columns: date (YYYY-MM-DD); year; month; day_of_month; day_of_week (1 = Monday ... 7 = Sunday); day_name; births (number of US births on that day, SSA counts).
- Note: SSA counts are about 2% higher than NCHS registered births for the overlapping years 2000-2003.

## us_births_2023_2024_weekend_delivery.csv
- Origin: CDC WONDER, Natality 2016-2025 expanded (D149), grouped by Weekday and Delivery Method, years 2023 and 2024: https://wonder.cdc.gov/natality-expanded-current.html
- Institution: Centers for Disease Control and Prevention, National Center for Health Statistics. Suggested citation: Centers for Disease Control and Prevention, National Center for Health Statistics. National Vital Statistics System, Natality on CDC WONDER Online Database. Data are from the Natality Records 2016-2025, as compiled from data provided by the 57 vital statistics jurisdictions through the Vital Statistics Cooperative Program. Accessed 2026-11-27.
- License: US government data, public domain; use subject to the CDC WONDER data use restrictions (statistical purposes only, no identification of individuals). National totals only.
- Columns: year; day_type (weekend, weekday); delivery_method (vaginal, cesarean, unknown = unknown or not stated); births (live births to US residents occurring in the US).

## us_births_2024_time_of_day_delivery.csv
- Origin: CDC WONDER, Natality 2016-2025 expanded (D149), grouped by Time of Day and Delivery Method, year 2024 (same citation and license as above).
- Columns: year; time_block (three-hour block of the time of birth, e.g. 06:00-08:59, or unknown); block_start_hour (0, 3, ..., 21; empty for unknown); delivery_method (vaginal, cesarean, unknown); births.

# Used in Analysis of Variance

## nist_ceramic_strength.csv
- See the entry above.

## nist_furnace_oxide_thickness.csv
- Origin: https://www.itl.nist.gov/div898/handbook/datasets/FURNACE.DAT (§3.5.1 Furnace Case Study, https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc51.htm)
- Author / institution: Barry Hembree, AMD; NIST/SEMATECH e-Handbook
- License: U.S. Government work (NIST), public domain in the U.S.
- Columns: run (1-21); zone (furnace zone 1-4); wafer (1-2 within zone and run); thickness_angstrom (oxide film thickness, Å)

## nist_machine_screw_diameters.csv
- Origin: https://www.itl.nist.gov/div898/handbook/datasets/MACHINE.DAT (NIST/SEMATECH e-Handbook of Statistical Methods, §3.5.2 Machine Screw Case Study, https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc52.htm)
- Author / institution: Barry Hembree, AMD; NIST/SEMATECH e-Handbook
- License: U.S. Government work (NIST), public domain in the U.S.; credit NIST/SEMATECH
- Columns: machine (1-3); day (1-3); time_of_day (AM/PM); sample (1-10 within session); diameter_in (pin diameter, inches, spec 0.125 ± 0.003)

## nist_machine_screw_throughput.csv
- Origin: table in §3.5.2.4, https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc524.htm
- Author / institution: Barry Hembree, AMD; NIST/SEMATECH e-Handbook
- License: U.S. Government work (NIST), public domain in the U.S.
- Columns: machine (1-3); day (1-3); parts_produced (parts per day from the machine counter)

## nist_strd_sirstv.csv
- Origin: https://www.itl.nist.gov/div898/strd/anova/SiRstv.dat (NIST Statistical Reference Datasets, ANOVA)
- Author / institution: James Ehrstein and M. Carroll Croarkin, NIST (unpublished NIST dataset)
- License: U.S. Government work (NIST), public domain in the U.S.
- Columns: instrument (probing instrument 1-5); resistivity_ohm_cm (bulk resistivity of a silicon wafer, ohm·cm; each value is the mean of 6 readings)
- Certified: between SS 5.11462616000000E-02 (df 4), within SS 2.16636560000000E-01 (df 20), F 1.18046237440255E+00, R² 1.90999039051129E-01, residual SD 1.04076068334656E-01

## rothamsted_oats_1926.csv
- **Origin:** agridat `rothamsted.oats` via https://vincentarelbundock.github.io/Rdatasets/csv/agridat/rothamsted.oats.csv. Primary source: Rothamsted Report 1925–26, "Replicated Experiments", p. 146, https://www.era.rothamsted.ac.uk/eradoc/article/ResReport1925-26-138-155 (doi:10.23637/ERADOC-1-84).
- **Author / institution:** Rothamsted Experimental Station; electronic version by David Clifford, packaged by Kevin Wright (agridat).
- **License:** report CC BY 4.0, © Lawes Agricultural Trust; agridat MIT.
- **Columns:** `block` (8 blocks of 12 plots), `plot_row`, `plot_col` (field position), `treatment_code` (original code), `nitrogen_dressing` (none / single / double), `nitrogen_source` (none / sulphate / muriate of ammonia), `application_time` (none / early / late), `grain_lb_per_plot`, `straw_lb_per_plot` (yields in lb per 1/40-acre plot). Grey Winter oats, Long Hoos field, 1926.

# Used in Correlation and Regression

## anscombe_quartet.csv

- **Origin:** F. J. Anscombe, "Graphs in Statistical Analysis", The American Statistician 27(1) (1973), 17-21. Values as distributed in R's `datasets::anscombe`, via Rdatasets: https://vincentarelbundock.github.io/Rdatasets/csv/datasets/anscombe.csv, reshaped to long format.
- **Author / institution:** Francis J. Anscombe (Yale University).
- **License:** The 44 numbers are factual values from a published table, distributed with base R (R Core Team). They are treated as public-domain facts.
- **Rows:** 44 (4 datasets x 11 points).
- **Columns:**
  - `dataset`: I, II, III, or IV
  - `x`, `y`: the coordinates (dimensionless, constructed data)

## nist_norris.csv

- **Origin:** NIST Statistical Reference Datasets (StRD), linear least squares regression, dataset `Norris`: https://www.itl.nist.gov/div898/strd/lls/data/Norris.shtml (data file https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Norris.dat, lines 61-96).
- **Author / institution:** J. Norris, National Institute of Standards and Technology (NIST), "Calibration of Ozone Monitors". StRD compiled by the NIST Statistical Engineering and Mathematical and Computational Sciences Divisions.
- **License:** NIST Statistical Reference Datasets (SRD 140), freely available from NIST. The data.gov catalog entry (https://catalog.data.gov/dataset/nist-statistical-reference-datasets-srd-140) lists the license https://www.nist.gov/open/license, which asks users to acknowledge NIST as the source. Standard Reference Data may carry copyright of the U.S. Secretary of Commerce under the SRD Act (15 U.S.C. 290e). Credit: "Data: NIST Statistical Reference Datasets, Norris (SRD 140)."
- **Rows:** 36 observations, in the order of the NIST file (not known to be time order).
- **Columns:**
  - `obs`: row number in the NIST file (1-36)
  - `customer_reading_ppb`: the customer's ozone monitor reading (NIST's response variable y)
  - `nist_reference_ppb`: NIST's measurement of the same ozone concentration (NIST's predictor variable x)
- **Units:** not stated by NIST. Parts per billion by volume is inferred from the 0-1000 range of the NIST ozone Standard Reference Photometer (NISTIR 6963).
- **Certified results (NIST):** B0 = -0.262323073774029 (SD 0.232818234301152), B1 = 1.00211681802045 (SD 0.429796848199937E-03), residual SD = 0.884796396144373, R^2 = 0.999993745883712, residual SS = 26.6173985294224 on 34 df, F = 5436385.54079785.

# Used in Hypothesis Testing (business example)

## asos_ab_tests_binary_metric.csv

- **Origin:** ASOS Digital Experiments Dataset, Open Science Framework, https://osf.io/64jsb/ (file `asos_digital_experiments_dataset.csv`, direct download https://osf.io/download/hq8sc/). Described in C. H. B. Liu, Â. Cardoso, P. Couturier, E. J. McCoy, "Datasets for Online Controlled Experiments", NeurIPS 2021 Datasets and Benchmarks Track, arXiv:2111.10198.
- **Author / institution:** C. H. Bryan Liu et al., ASOS.com (AI & Data Science Platform) and Imperial College London.
- **License:** CC BY 4.0 (OSF project license; also stated in the OSF `metadata.html`). Attribution: cite the paper above.
- **Subset:** Only `metric_id == 1` of the original file, the one binary metric (variance equals mean(1 - mean) exactly; counts times means are integers). 6,039 rows, 78 experiments, 99 control-vs-treatment comparisons, real ASOS.com online experiments run 2019-2020. What metric 1 measures is withheld by ASOS (anonymised); treat it as "share of visitors who converted".
- **Columns:**
  - `experiment_id`: anonymised experiment hash
  - `variant_id`: treatment arm compared against the control (1, 2, 3 for multi-variant tests)
  - `days_since_start`: checkpoint time in days since the experiment started (12-hourly or daily looks)
  - `visitors_control`, `visitors_treatment`: cumulative visitors enrolled in each arm up to the checkpoint
  - `conversions_control`, `conversions_treatment`: cumulative visitors with metric 1 = 1 (original `count * mean`, rounded; rounding error < 1e-9)
- **Notes:** Values are cumulative, so each row is one "peek" at the running test. The conversion rate rises over time inside an experiment because a visitor has more days to convert.

# Used in Descriptive Statistics (business example, bimodal data)

## nyc_taxi_tips_2024_03_sample.csv

- **Origin:** NYC Taxi & Limousine Commission (TLC) Trip Record Data, https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page, file `yellow_tripdata_2024-03.parquet` (https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-03.parquet, SHA-256 2d4cdc8fb96726cdd3803b13b02d2e61e71d45720aff0ebc693a8bdd1f249823, 3,582,628 trips). Data dictionary: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf (version of March 18, 2025).
- **Author / institution:** NYC Taxi and Limousine Commission. Records are submitted by the technology providers (vendors) of the taxi meters; TLC "makes no representations as to the accuracy of these data".
- **License:** NYC Open Data. NYC Administrative Code §23-502(d): public data sets "shall be made available without any registration requirement, license requirement or restrictions on their use"; NYC Open Data FAQ (https://www.nyc.gov/opendata/get-started/FAQs): "There are no restrictions on the use of Open Data." Credit: "Data: NYC Taxi and Limousine Commission, TLC Trip Record Data."
- **Subset:** Trips with `payment_type` 1 (card) or 2 (cash), `fare_amount > 0`, `tip_amount >= 0`, `total_amount > tip_amount`, pickup in March 2024 (3,063,793 eligible trips). Simple random sample of 10,000 with pandas `DataFrame.sample(n=10000, random_state=2024)`, sorted by pickup time. Sampling script reproduced in `authoring/briefs/statistics/descriptive_statistics_bimodal.md`.
- **Columns:**
  - `pickup_datetime`: meter engaged, local New York time (original `tpep_pickup_datetime`)
  - `vendor_id`: meter technology provider (1 = Creative Mobile Technologies, 2 = Curb Mobility)
  - `payment_type`: `card` or `cash`
  - `trip_distance_mi`: trip distance in miles reported by the taximeter
  - `fare_usd`: time-and-distance fare from the meter, US dollars
  - `total_before_tip_usd`: original `total_amount - tip_amount` (fare plus surcharges, taxes, tolls, airport fee), US dollars
  - `tip_usd`: tip in US dollars. Automatically populated for card tips; cash tips are not recorded (so every cash trip has 0).
