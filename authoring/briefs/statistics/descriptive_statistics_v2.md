# Research brief: Descriptive Statistics (1.1), version 2

Notebook: `src/statistics/descriptive_statistics.ipynb`.

**Main thread:** a $250 air-quality sensor next to a regulatory monitor. It uses daily PM2.5 from a PurpleAir sensor collocated with the federal-equivalent reference monitor at Hattie Avenue, Winston-Salem, North Carolina (517 days, March 2018 to October 2019). A second file holds all 49 collocated sensors in 15 states from the same EPA study, used for skew, outliers and box plots. A third holds the sensor's two internal laser counters, A and B, used for EPA's real outlier rule. All of it is U.S. EPA public-domain data from Barkjohn, Gantt and Clements (2021).

It keeps the old notebook's strongest lesson. On 89% of days the sensor reads higher than the reference. Mean, median and trimmed mean all agree about the sensor, and all of them are biased by the same 5 µg/m³. A robust summary cannot remove a bias that every measurement shares. Only a comparison with a better instrument (calibration) can.

**Secondary:** Old Faithful (bimodal durations) stays. Reuse the verified material in `descriptive_statistics.md`.

**History box:** Michelson 1879, short version below.

US household income (Census) was considered. It is a good mean-versus-median story, but it has no shared-bias lesson, and the published medians come from survey microdata with weights, which is more than 1.1 needs. It is not used.

---

## Story

### Main thread: can you trust the $250 sensor on your neighbour's porch?

**The problem.** Fine particulate matter (PM2.5, particles under 2.5 µm) is the air pollutant most closely tied to heart and lung disease. The official U.S. numbers come from regulatory monitors at fixed sites. A federal reference method (FRM) monitor weighs particles collected on a filter. A federal equivalent method (FEM) monitor is a continuous instrument certified to match it, such as a beta-attenuation monitor or a Teledyne T640 optical spectrometer. These instruments are expensive and sparse. Community groups, schools and individuals buy PurpleAir sensors instead. The paper gives the price of an outdoor unit as USD 230 to 260 and reports more than 10,000 PurpleAir sensors worldwide, with thousands reporting publicly across the US. Each unit holds two Plantower PMS5003 laser-scattering particle counters (channels A and B), a Bosch BME280 temperature/humidity/pressure sensor, and WiFi. It counts light scattered by particles and converts the counts to a mass using assumptions about particle density and optics. Those assumptions do not hold everywhere, and humid particles swell and scatter more light.

**Who and what.** Karoline K. Barkjohn, Brett Gantt and Andrea L. Clements, U.S. EPA (Office of Research and Development and Office of Air Quality Planning and Standards, Research Triangle Park, NC), collected 24-hour averages from PurpleAir sensors placed next to FRM/FEM monitors by state, local and tribal agencies and by EPA. Paper Table 1 reports 50 sensors at 39 sites in 16 states, from 29 September 2017 to 13 January 2020, for 12,635 sensor-reference pairs.

Source: Barkjohn, K. K., Gantt, B., and Clements, A. L., "Development and application of a United States-wide correction for PM2.5 data collected with the PurpleAir sensor", *Atmospheric Measurement Techniques* 14, 4617–4637, published 22 June 2021, https://doi.org/10.5194/amt-14-4617-2021 (open access, CC BY 4.0; also PMC8422884).

**What they found (quotable).**
- Raw PurpleAir data "overestimate PM2.5 concentrations by about 40% in most parts of the U.S." (abstract).
- Their U.S.-wide correction (paper Eq. 10): PM2.5 = 0.524 × PA_cf1 − 0.0862 × RH + 5.75, where PA_cf1 is the A/B-averaged "cf_1" output in µg/m³ and RH is in percent. It cut the RMSE from about 8 to 3 µg/m³, against a mean reference concentration of 9 µg/m³.
- QA rule for the two internal counters: a 24-h average is dropped when channels A and B differ by more than 5 µg/m³ **and** by more than 61%. The 61% is two standard deviations of the A–B percent difference, defined as (A − B)·2/(A + B). The rule removed 2.1% of the data. The paper notes that disagreements "may be caused by spiders, insects, or other minor blockages". Three sensors (AK3, CA7, WA5) were dropped entirely.
- The overestimate grows with relative humidity between about 30% and 80% RH.
- Use: the correction, later extended for heavy smoke, is applied to PurpleAir data on the AirNow Fire and Smoke Map. Sensor data joined that map in a pilot launched in August 2020 (EPA, "Technical Approaches for Sensor Data on the AirNow Fire and Smoke Map", https://www.epa.gov/air-sensor-toolbox/technical-approaches-sensor-data-airnow-fire-and-smoke-map).

**The site for the main thread.** The sensor is "NC4" in the paper, listed in supplement Table S2 as "Clean Air Carolina Forsyth County". Clean Air Carolina is a North Carolina nonprofit. The monitoring site is AQS 37-067-0022 (lat 36.1107, lon −80.2264), in the 1300 block of Hattie Avenue, Winston-Salem, Forsyth County, an urban site with residential land use (EPA AQS site report via NC DEQ, https://deq.nc.gov/media/27702/open). The site has an FEM Teledyne T640X running continuously, plus FRM filter samplers that run every third day. The main file uses the continuous FEM only, which gives one row per day.

**Why the regulations make this a descriptive-statistics story.** The PM2.5 standards are written as descriptive statistics (EPA NAAQS table, https://www.epa.gov/criteria-air-pollutants/naaqs-table):
- **Annual primary standard: 9.0 µg/m³**, as an "annual mean, averaged over 3 years". It was lowered from 12.0 on 7 February 2024, published 6 March 2024 at 89 FR 16202, effective 6 May 2024.
- **24-hour standard: 35 µg/m³**, as a "98th percentile, averaged over 3 years". This is a quantile, not a maximum. Both forms date from the first PM2.5 standards in 1997 (annual 15, 24-hour 65; Federal Register 62 FR 38652, 18 July 1997).
- **The regulator's own quantile rule** (40 CFR Part 50, Appendix N, section 4.5, Table 1) does not interpolate. Sort the year's daily values in descending order. The 98th percentile is the n-th largest, where n = 1 for 1 to 50 samples, 2 for 51 to 100, and so on up to 8 for 351 to 366. With a full year of daily data the 7 worst days are ignored. Daily values are truncated to one decimal first. The annual mean is built from quarterly means.
- **AQI categories for PM2.5** (40 CFR 58 Appendix G, 2024 revision): Good 0.0–9.0; Moderate 9.1–35.4; Unhealthy for Sensitive Groups 35.5–55.4; Unhealthy 55.5–125.4; Very Unhealthy 125.5–225.4; Hazardous ≥ 225.5 µg/m³ (24-h). The Good/Moderate boundary now equals the annual standard.

At Hattie Ave the reference monitor puts 34% of days above 9.0 µg/m³ (Moderate). The uncorrected sensor puts 69% of days there. The same air gets two different answers to a question the public cares about.

**Outlier stories in the 49-site file (real events, not errors).**
- **Sacramento, Camp Fire.** Site "CA1" is AQS 06-067-0010 (lat 38.568, lon −121.493, Sacramento County), an FRM filter sampler on a one-in-three-day schedule. On **13 November 2018** the reference recorded **108.8 µg/m³**, the maximum of the whole national dataset, and the uncorrected PurpleAir read 256.3. The Camp Fire started on 8 November 2018 in Butte County, killed 85 people, destroyed 18,804 structures and was contained on 25 November. Sacramento-area school districts closed on 16 November because of the smoke (Wikipedia, "Camp Fire (2018)"). The filter sampler only ran on 13 and 21 November (31.8) during the fire. Smoke days in between were not sampled. That is a lesson about sampling as well as about outliers.
- **Fairbanks, Alaska, June 2019.** Site "AK1" (AQS 02-090-0034, Fairbanks NCore). The reference read 59.1, 39.5, 53.05 and 60.0 µg/m³ on 27 to 30 June 2019, against a site median of 3.9. In late June 2019 wildfire smoke, including from the lightning-caused Shovel Creek Fire, gave Fairbanks "the worst air quality of any city in the United States" on Sunday 30 June 2019, according to the EPA as cited by The Weather Channel (https://weather.com/news/news/2019-06-30-alaska-fires-impacts-air-quality). That is the same day as the dataset's maximum for AK1 (60.0). A Reuters report of 10 July 2019 speaks of "some of the world's worst air pollution" in the Fairbanks area (https://www.claimsjournal.com/news/west/2019/07/10/291894.htm; see also https://akfireinfo.com/2019/07/07/shovel-creek-fire-regional-smoke-impacts-fairbanks-and-fire-aviation-assets/).
- **Fourth of July fireworks at Hattie Ave.** On 2018-07-04 the reference read 12.7 and the sensor 29.4. On 2019-07-04 the readings were 13.0 and 29.9. These are not extreme for the reference, but they are among the sensor's highest ratios. This is a small, relatable spike.

### History box: Michelson 1879 (short)

Reuse facts verified in `authoring/briefs/statistics/descriptive_statistics.md`. Keep it to one paragraph and, if wanted, one figure:
- In June and July 1879, Albert A. Michelson, a 26-year-old instructor at the U.S. Naval Academy, measured the speed of light with an improved Foucault rotating mirror on a base of about 2,000 ft. He recorded 100 sets. Mean 299,852 km/s in air. Final value 299,944 ± 51 km/s in vacuum, rounded to 299,940.
- The speed of light is now exactly 299,792.458 km/s. He was 152 km/s high, about three times his own ± 51. Mean, median and trimmed mean of his 100 values all sit about 150 km/s above the truth. Only 2 of his 100 values lie below the modern value converted back to his "in air" units (299,700.5).
- The bridge to the main thread: a hundred careful repetitions shrank the scatter but not a bias that all of them shared. The PurpleAir does the same thing every day. Michelson's 1880 paper says that "after this time, no set of observations nor any single observation was omitted", which is an honest outlier policy worth quoting.
- `michelson_1879.csv` stays in the data folder. The writer can compute the three summaries in one cell, or just quote them.

### Historical notes on the methods (verified in v1, reuse)

- "Histogram" was coined by Karl Pearson in his Gresham lectures in 1891 (some sources say 1892 or 1895).
- Tukey's box plot: *Exploratory Data Analysis* (1977), with whiskers to the most extreme point within 1.5 IQR.
- n − 1: "Bessel's correction". No reliable source was found for who introduced it first. Do not attribute it.
- New for v2: regulators write standards as descriptive statistics. Since 1997 the U.S. PM2.5 standard has used an annual mean and a 98th percentile (see above). The 98th percentile means a few extreme days do not decide compliance. That is robustness written into law.

---

## Data

All three files come from the EPA dataset "Dataset Development and Application of a United States wide correction for PM2.5 data collected with the PurpleAir sensor", DOI https://doi.org/10.23719/1522388. The download is https://pasteur.epa.gov/uploads/10.23719/1522388/Data_DevelopmentUSPAcorrection_210408.zip (data.gov catalog: https://catalog.data.gov/dataset/dataset-development-and-application-of-a-united-states-wide-correction-for-pm2-5-data-coll). Publisher: U.S. EPA Office of Research and Development, contact Karoline Barkjohn. The catalog's license is the EPA ScienceHub license (https://pasteur.epa.gov/license/sciencehub-license.html). It says EPA data are "by default in the public domain and ... not subject to domestic copyright protection under 17 U.S.C. § 105". Credit: Barkjohn, Gantt & Clements (2021), U.S. EPA.

The zip's `Full24hrdataset.csv` (12,430 rows, 31 columns, 6.4 MB) and `Fig1.csv` were reshaped into the three tidy files below. Raw files were not committed. My recomputations checked the raw file in three ways:
- The data dictionary's corrected column `PM25PARHcor` equals 0.524·cf1 − 0.0862·RH + 5.75 to within 0.012 µg/m³ (rounding).
- The 12,430 raw rows plus 205 Delaware rows (sensor DE1, in paper Table 1 but not in the public file) give the paper's 12,635.
- The public file has 49 sensors in 15 states.

### `src/statistics/data/pm25_sensor_vs_reference_forsyth_nc.csv` (517 rows, 17 KB)

The main thread. Sensor NC4 at Hattie Ave, Winston-Salem, NC, with only the continuous FEM reference (Teledyne T640X at 16.67 LPM), one row per day, 2018-03-25 to 2019-10-24 (not every day; 517 of about 580).

| column | meaning |
|---|---|
| `date` | day (YYYY-MM-DD), 24-h average |
| `reference_pm25_ug_m3` | FEM reference PM2.5 (Teledyne T640X), µg/m³ |
| `purpleair_pm25_ug_m3` | PurpleAir PM2.5, "cf_1" output, average of channels A and B, µg/m³, uncorrected |
| `purpleair_rh_pct` | relative humidity from the PurpleAir's internal sensor, % (1 missing) |
| `purpleair_temp_C` | temperature from the PurpleAir's internal sensor, °C (1 missing). It reads warm because the sensor sits inside the housing. |

### `src/statistics/data/pm25_sensor_vs_reference_us.csv` (9,707 rows, 439 KB)

All 49 sensors, one row per sensor-day. Where a site had several reference monitors on the same day (2,199 sensor-days, e.g. a continuous FEM plus one or two FRM filter samplers), the reference values were **averaged**. `n_reference_monitors` records how many were averaged. The PurpleAir value is identical across those raw rows (checked).

| column | meaning |
|---|---|
| `site_id` | sensor ID as in the paper (e.g. `NC4`, `CA1`, `AK1`). Two letters = state |
| `state` | two-letter state code |
| `region` | the paper's region: North, West, Central Southwest, Southeast, Alaska |
| `date` | day (YYYY-MM-DD) |
| `reference_pm25_ug_m3` | FRM/FEM reference PM2.5, µg/m³ (mean over collocated reference monitors that day) |
| `n_reference_monitors` | number of reference measurements averaged (1 to 4) |
| `purpleair_pm25_ug_m3` | PurpleAir PM2.5 cf_1, A/B average, µg/m³, uncorrected |
| `purpleair_rh_pct` | PurpleAir relative humidity, % |

### `src/statistics/data/purpleair_ab_channels.csv` (20,721 rows, 473 KB)

From `Fig1.csv`: the two internal counters of each sensor, as 24-h averages, before QA, for 53 sensors.

| column | meaning |
|---|---|
| `sensor_id` | sensor ID (includes AK3, CA7, WA5, which were later excluded) |
| `channel_a_pm25_ug_m3` | channel A PM2.5 cf_1, µg/m³ |
| `channel_b_pm25_ug_m3` | channel B PM2.5 cf_1, µg/m³ |
| `flagged_by_epa` | `True` if EPA flagged the day for A/B disagreement (raw label ">abs(2sd)") |

### Reference results (our recomputation with pandas defaults unless stated; use these to check the notebook)

**Hattie Ave, `pm25_sensor_vs_reference_forsyth_nc.csv`, n = 517**

| | reference | PurpleAir (raw) |
|---|---|---|
| mean | 8.099 | 13.906 |
| median | 7.421 | 12.687 |
| 10% trimmed mean (`scipy.stats.trim_mean(x, 0.1)`) | 7.820 | 13.326 |
| s (ddof=1) | 3.362 | 7.792 |
| σ̂ (ddof=0) | 3.358 | 7.784 |
| Q1 / Q3 (linear) | 5.625 / 10.221 | 7.614 / 18.807 |
| IQR | 4.596 | 11.193 |
| MAD about the median | 2.063 | 5.460 |
| min / max | 1.783 / 19.567 | 1.414 / 42.915 |
| skewness (pandas) | 0.77 | 0.64 |
| points above Q3 + 1.5·IQR | 8 (fence 17.115) | 3 (fence 35.596) |
| days > 9.0 µg/m³ (AQI Moderate or worse) | 33.7% | 69.2% |
| days > 35.4 µg/m³ | 0 | 3 |

- Sensor minus reference, per day: mean 5.807, median 5.036, 10% trimmed mean 5.367, s 5.007, Q1 1.777, Q3 8.698. **89.2% of days are positive.**
- Ratio sensor/reference (days with reference ≥ 1): median 1.68. Ratio of means 1.72. Higher at Hattie Ave than the paper's national "about 40%".
- After EPA Eq. 10 (needs RH; 1 row NaN): corrected mean 8.857, median 8.167, mean difference from reference 0.76.
- Pearson r between sensor and reference: 0.896. Mention it only as a forward pointer to 1.5. Do not teach correlation here.
- Humidity: the median ratio is 1.33 for RH ≤ 40%, 1.72 for 40–50%, 1.88 for 50–60%, 1.61 above 60%. By quarter: Q1 1.56, Q2 1.58, Q3 1.89, Q4 1.41.
- Reference outliers above the fence: 2018-05-05 (19.567), 2018-05-10 (19.142), 2019-02-03 (18.854), 2018-12-13 (18.146), 2019-01-18, 2018-05-03, 2018-05-14, 2018-11-19. Sensor outliers: 2019-09-30 (42.915), 2019-06-06 (36.446), 2019-10-01 (36.009).
- One-bad-value demo: change the first reference value 5.179 to 5179 (a units slip). The mean goes 8.10 → 18.11, s 3.36 → 227.44, and the median 7.421 → 7.450.
- Quantile methods: for this data Q1/Q3 agree across all NumPy methods for the reference, and differ only in the 2nd decimal for the sensor (e.g. Q1 7.614 linear vs 7.586 weibull). The 98th percentile differs more: reference 16.498 (linear), 16.433 (lower), 16.545 (weibull).
- Regulatory 98th percentile (Appendix N rank rule) vs NumPy linear, by calendar year (partial years, so **not** design values):
  - 2018: n = 241, rank 5, reference 17.44 (NumPy 17.35), sensor 31.22 (30.48)
  - 2019: n = 276, rank 6, reference 15.47 (15.27), sensor 32.03 (31.48)
  - Annual means: reference 8.16 (2018) and 8.05 (2019); sensor 13.63 and 14.15.
- Bin counts from `np.histogram_bin_edges` on the reference: auto 16, fd 16, sturges 11, scott 13, sqrt 23.

**49 sites, `pm25_sensor_vs_reference_us.csv`, n = 9,707**
- Reference: mean 7.898, median 6.879, s 5.114, skew 2.53, Q1 4.542, Q3 9.979, max 108.8. PurpleAir: mean 11.822, median 8.590, s 10.758, skew 3.24, max 256.31.
- Pooled sensor − reference: mean 3.925, median 2.162. Per-site median difference: from −1.84 to 12.26, median 2.28.
- Median ratio by region: Alaska 0.96, Central Southwest 1.03, West 1.20, North 1.57, Southeast 1.63. The bias depends on place. Hattie Ave is a Southeast site.
- Sacramento CA1 (161 days): reference mean 8.999, median 6.400, s 10.096, 10% trimmed mean 7.404. Without the Camp Fire day: mean 8.375, median 6.400, s 6.288. One day of 161 moves the mean by 0.6 and s by 3.8, and leaves the median unchanged. 9 days are above the upper fence (19.65).
- Fairbanks AK1 (97 days): reference mean 6.549, median 3.900, s 10.292. 11 days above the upper fence (9.3).

**A/B channels, `purpleair_ab_channels.csv`, n = 20,721**
- Percent difference p = (A − B)·2/(A + B): mean 0.0689, **s = 0.3042, so 2s = 60.8%**. This reproduces the paper's "2 SD = 61%".
- Flagged: 428 (2.07%; the paper says 2.1%).
- The rule (|A − B| > 5) & (|p| > 0.61) reproduces 20,717 of 20,721 EPA flags. The 4 mismatches have |p| between 0.6077 and 0.6091, right at the boundary. The paper rounded 60.8% to 61%.

**Old Faithful and Michelson:** reference results in `descriptive_statistics.md` (unchanged).

### DATA_SOURCES entry

```markdown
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
```

---

## Images

Downloaded to `_static/statistics/`. Both were viewed after download.

| file | source | author | license | suggested caption |
|---|---|---|---|---|
| `descriptive_camp_fire_smoke_sacramento_2018.jpg` (1280 × 853) | https://commons.wikimedia.org/wiki/File:Camp_Fire_pollution_in_Sacramento,_CA.jpg | Quintin Soloviev (own work), 18 November 2018 | CC BY 4.0 | *Downtown Sacramento under smoke from the Camp Fire, 18 November 2018. Five days earlier the reference monitor in this dataset recorded 108.8 µg/m³, the highest day in the whole study. Photo: Quintin Soloviev, via Wikimedia Commons, CC BY 4.0.* |
| `descriptive_air_monitoring_station_reno.jpg` (1280 × 934) | https://commons.wikimedia.org/wiki/File:Air_Monitoring_station,_Reno,_Nevada.jpg (from Flickr, https://www.flickr.com/photos/brewbooks/3122790691/) | brewbooks, 22 October 2008 | CC BY-SA 2.0 | *Rooftop inlets of a regulatory air-monitoring station in Reno, Nevada, which measures PM2.5 among other pollutants. Instruments like these are the "reference" a low-cost sensor is checked against. Photo: brewbooks, via Wikimedia Commons, CC BY-SA 2.0.* |

Already in `_static/statistics/` from v1 and reusable: `michelson_portrait.jpg` (PD), `michelson_1879_rotating_mirror_fig1.png` (PD), `old_faithful_eruption.jpg` (NPS, PD). Captions are in the old brief.

I found no openly licensed photo of a PurpleAir unit on Wikimedia Commons. Do not take one from PurpleAir's or an agency's website. Describe the unit in words: two laser counters, a fan and a humidity sensor in a small white housing. The best figure for the A/B story is code-generated: channel A vs channel B scatter with the EPA-flagged days in red, which reproduces the paper's Fig. 1.

Do not overstate the Reno photo. The uploader's description lists the pollutants monitored there, but it does not say which instrument is which.

---

## Useful links

All opened and checked (HTTP 200 or page content read) on 2026-11-27.

1. Barkjohn, Gantt & Clements (2021), the paper behind the data, open access: https://amt.copernicus.org/articles/14/4617/2021/. Section 3.2.3 (A/B channels) is a readable real-world outlier rule.
2. EPA, "Technical Approaches for Sensor Data on the AirNow Fire and Smoke Map": https://www.epa.gov/air-sensor-toolbox/technical-approaches-sensor-data-airnow-fire-and-smoke-map. Includes a 25-minute EPA video, "Technical Approaches for PurpleAir Data on the AirNow Fire and Smoke Map": https://www.youtube.com/watch?v=fhiV5oZZfTE. The map itself: https://fire.airnow.gov/
3. EPA NAAQS table, where the annual mean and the 98th percentile appear in the law: https://www.epa.gov/criteria-air-pollutants/naaqs-table
4. NIST/SEMATECH e-Handbook, "Measures of Scale" (robust vs non-robust spread): https://www.itl.nist.gov/div898/handbook/eda/section3/eda356.htm. Also on box plots: https://www.itl.nist.gov/div898/handbook/eda/section3/boxplot.htm
5. NumPy docs: `numpy.quantile` (the 13 `method` options): https://numpy.org/doc/stable/reference/generated/numpy.quantile.html, and `numpy.histogram_bin_edges` (bin-width rules): https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html
6. StatQuest, "Histograms, Clearly Explained": https://www.youtube.com/watch?v=qBigTkBLU6g

---

## AI tip ideas

1. **Reproduce a real outlier rule.** Prompt: "EPA flagged PurpleAir days when channels A and B differ by more than 5 µg/m³ and 61%, where 61% is two standard deviations of the percent difference (A−B)·2/(A+B). Explain why they combined an absolute and a relative threshold." Look for: relative differences blow up at low concentrations, and absolute differences are normal at high ones. Check: compute s of the percent difference from `purpleair_ab_channels.csv` (0.304, so 2s = 60.8%). Apply the rule and count how many of the 428 EPA flags you reproduce (all but 4, which sit at the boundary).
2. **Which quantile does the regulator use?** Prompt: "How does 40 CFR Part 50 Appendix N compute the annual 98th percentile of daily PM2.5, and how does it differ from `numpy.quantile` with the default method?" Look for: rank from the table (n-th largest, n = ceil(samples/50)), no interpolation, values truncated to 0.1 µg/m³. Check: implement both on the 2019 Hattie Ave reference values (15.47 vs 15.27). Ask the assistant to state which NumPy `method` comes closest, then test its claim.
3. **Why n − 1?** Prompt as in v1. Check by simulation (average `np.var(ddof=0)` vs `ddof=1` over many samples of size 5). Optional realistic twist: take the 517 reference days as a "population", draw many samples of 5 days, and compare the averages of the two estimators with the population variance (ddof=0 over all 517, = 3.358² ≈ 11.28).

---

## Notes for the writer

- **The central lesson, said plainly.** At Hattie Ave the sensor's mean, median and trimmed mean are 13.9, 12.7 and 13.3. The reference's are 8.1, 7.4 and 7.8. Switching to a robust summary changes the sensor's number by about 1 µg/m³. The shared bias is about 5 µg/m³, and no choice of summary touches it. Only the comparison with the reference reveals it. That is the reason for collocation, and it is the Michelson lesson in a modern setting.
- **Robust summaries do matter for real outliers.** Use Sacramento: one Camp Fire day out of 161 moves the mean by 0.6 µg/m³ and s from 6.3 to 10.1, and leaves the median unchanged. Ask: is that day an error? No. It is the most important day of the year for public health. Robust vs non-robust is about what question you ask, not about deleting data.
- **Skew.** PM2.5 is right-skewed (national reference skew 2.5, mean 7.90 above median 6.88). Hattie Ave is only mildly skewed (0.77), and its highest reference day is 19.6 µg/m³: no smoke episode shows up in its record. Use the 49-site file or Sacramento/Fairbanks for histograms of heavy skew. A log-scale x axis or `bins="fd"` makes a good bin-width discussion.
- **Box plots.** Box plots by `region` or by a handful of `site_id`s, side by side for reference and sensor, show both spread and bias at a glance. The 1.5·IQR rule flags 8 reference days at Hattie Ave. None is an error.
- **Units and names.** µg/m³ throughout. PM2.5 means particles with aerodynamic diameter ≤ 2.5 µm. "Reference" = FRM/FEM regulatory monitor. Say once that FEM instruments are themselves certified against the filter method, so the reference is not "truth" either, only much better. The FRM-vs-FEM spread at the same site (in the raw data, up to 9 µg/m³ on the same day, median 0.9) is a fair aside if wanted.
- **Do not claim compliance or violation.** The Hattie Ave years are partial and the means are not quarterly-weighted design values. Say "the sensor would suggest X% of days were Moderate", not "Winston-Salem violated the standard".
- **cf_1 vs cf_atm.** PurpleAir reports two mass conversions. They agree below about 25 µg/m³ and diverge above it. The files keep only cf_1, which EPA's correction uses. Do not explain the Plantower internals beyond one sentence. The documentation is thin.
- **What the correction is and is not.** Applying EPA's Eq. 10 is a one-line formula and fine here, to show the bias disappearing (mean difference 5.8 → 0.76). *Deriving* such a correction is regression, owned by 1.5 (Correlation and Regression). Point forward, do not fit. 1.5 uses NIST Norris (ozone calibration), so this sensor dataset does not collide with 1.5's story. Keep the fitting out of 1.1.
- **The bias is not constant.** It depends on place (Alaska and the West ≈ 1.0–1.2×, Southeast/North ≈ 1.6×) and on humidity. This is an honest "what happens if the assumption fails" moment: one correction factor does not fit all sites.
- **Sampling schedule.** Sacramento's FRM runs every third day, so the dataset sees only 2 of the smoky Camp Fire days. Summaries describe the days measured, not necessarily all days.
- **Duplicates in the raw data.** If the writer ever goes back to the raw EPA file, one sensor-day can appear up to 4 times (one per reference monitor). Counting rows will then overweight multi-monitor sites. The tidy files have already handled this.
- **Engineer's questions:** Would you buy this sensor to decide whether to open the windows? (Yes for "is today worse than yesterday", since r = 0.9, but not for "is today above 9.0".) How many days of collocation do you need before you trust a bias estimate? (That points forward to 1.2.) Is the bias bigger on humid days? Does one summer of data describe a winter? Which number would you put on a public map, and why did EPA choose a correction rather than a median?
- **Old Faithful** still fits as the "mean describes no eruption" example. Bimodality is something PM2.5 does not show. Keep it short.
- **Data age.** The data run from 2017 to early 2020. That is recent and relatable, but not current. If the writer wants to say "today", point to the live Fire and Smoke Map link rather than implying the data is current.
