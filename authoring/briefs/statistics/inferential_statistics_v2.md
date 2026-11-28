# Brief: Inferential Statistics (1.2, `src/statistics/inferential_statistics.ipynb`)

The main thread is NHANES: how does the CDC know the average height of US adults, and how sure is it? The most recent cycle with published body-measurement reference tables is **August 2021 to August 2023**. NCHS published its anthropometric reference report for it in June 2025, with the mean and standard error of adult height by sex. I reproduced the CDC's published numbers exactly from the public microdata (weighted mean and Taylor-linearized SE). The simple-random-sample t-interval does **not** contain the CDC's mean, and the reason is a concrete design feature of this cycle (age oversampling). That gives the notebook a real "what assumption failed?" moment instead of a fake one.

The second application is an engineering-lab batch acceptance problem built on the NIST/SEMATECH ceramic strength data (JAHANMI2): 480 silicon nitride flexure bars from two material batches tested in eight labs. NIST's own analysis found a batch effect of about 75 MPa that "was completely unexpected by the scientific investigators". Gosset appears as a short history box. NHANES heights replace Macdonell's criminals as the known population for replaying Gosset's samples-of-4 experiment, and they work well for it (checks below).

All numbers below were computed with the project `.venv` (pandas 3.1, scipy 1.18) from the files in `src/statistics/data/`.

---

## Story

### 1. Main thread: how tall are US adults, and how sure is the CDC? (NHANES, August 2021 to August 2023)

**What NHANES is.** The National Health and Nutrition Examination Survey, run by the CDC's National Center for Health Statistics (NCHS). Participants are interviewed at home, then examined in **mobile examination centers (MECs)**, trailers staffed by full-time health technicians who follow a written protocol. The NCHS report puts it like this: "Surveys were conducted on a periodic basis from 1960 to 1994. NHANES became a continuous survey in 1999 and continued through March 2020, when data collection was paused due to the COVID-19 pandemic. NHANES data collection resumed in August 2021 using a new sample design."

**How height is measured.** "Standing height or stature ... were measured to the nearest 0.1 centimeter ... Standing height was measured with a wall-mounted stadiometer. ... Weight and standing height values were recorded automatically. ... All results were based on a single body measurement examination." (Report, Methods.)

**Why it matters.** The report gives the uses: public health research, health and safety policy, clinical practice, and product development. Height is the denominator of BMI, which is how obesity is defined. Designers of seats, cockpits, workstations, and protective equipment also use anthropometric reference tables. The relatable hook: when the CDC says "the average American man is 5 ft 9 in", that is a statistical estimate with a standard error, made from about 2,700 measured men.

**The published numbers** (Fryar et al. 2025, Table 7, "Height in centimeters for adults age 20 and older"; Table 8 in inches). "Sample size is unweighted; estimates are weighted."

| group | examined n | mean (cm) | SE of mean (cm) | 5th | 50th | 95th |
|---|---|---|---|---|---|---|
| men 20+ | 2,690 | 175.1 | 0.3 | 162.2 | 175.2 | 187.2 |
| women 20+ | 3,307 | 161.2 | 0.2 | 149.6 | 161.2 | 172.5 |

Inches (Table 8): men 68.9 (SE 0.1), women 63.5 (SE 0.1). The text of the report says: "the average man age 20 and older ... was 68.9 inches (just under 5 feet 9 inches) tall ... The average woman age 20 and older ... was 63.5 inches (5 feet 3.5 inches) tall". By age group, men's mean height falls from 176.3 (20 to 29) to 170.5 (80+), and women's from 163.5 to 156.8. Older cohorts are shorter, which matters below.

*Note:* The PDF text layer drops decimal points ("1751 03" for 175.1 and 0.3). I confirmed the decimals by reproducing every value from the microdata (reference results below).

**How the CDC computes it** (Report, Statistical Analysis, verbatim): "Data were weighted using examination sample weights to produce national estimates. The NHANES examination sample weights incorporate the differential probabilities of selection and include adjustments for noncoverage and nonresponse. Standard errors were estimated using SUDAAN by Taylor series linearization because of the complex sample design." Reliability rule: estimates are shown if they have at least 8 degrees of freedom and a relative SE of at most 30%.

**The design of this cycle, and why it matters for our interval.** From the DEMO_L documentation (Analytic Notes): the cycle drew "a multi-year, stratified, clustered four-stage sample ... However, notable design changes were made to adapt to the pandemic environment, including no person-level oversampling by race and Hispanic origin and income. ... Additionally, person-level oversampling based on age group was added." The NHANES 2021 to 2023 overview page says this was the first cycle where "all the people encountered in a household who were ages 0–19 years and 60 years and older were selected", while only one adult aged 20 to 59 was chosen at random in households with one to three such adults (two if four or more). The cycle has 30 PSUs (counties) in 15 masked strata.

So the unweighted sample has too many people aged 60+ (they are 46.6% of examined men, against 29.4% of the weighted population), and older people are shorter. The unweighted mean is pulled down by about 0.6 cm. This is the honest explanation the notebook can give, and the data show it directly.

**Response rates.** Examination response rate 25.6% (report) or 25.7% (overview page; unweighted interview rate 34.6%). The weights' nonresponse adjustments try to correct for this. It is worth one sentence: a confidence interval covers sampling error, and it cannot fix who chose not to take part.

**Scale.** The 2,690 + 3,307 = 5,997 examined adults with a height carry exam weights summing to 242.8 million. On average each measured adult stands in for about 40,500 US adults.

Sources:
- Fryar CD, Gu Q, Afful J, Carroll MD, Ogden CL. *Anthropometric reference data for children and adults: United States, August 2021–August 2023.* Vital Health Stat 3. 2025 Jun;(50):1–28. DOI: https://dx.doi.org/10.15620/cdc/174595 . PDF: https://www.cdc.gov/nchs/data/series/sr_03/sr03-050.pdf (public domain: "All material appearing in this report is in the public domain and may be reproduced or copied without permission; citation as to source, however, is appreciated."). PubMed Central copy: https://pmc.ncbi.nlm.nih.gov/articles/PMC13054663/
- NHANES August 2021 to August 2023 overview: https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/overviewbrief.aspx?Cycle=2021-2023
- DEMO_L documentation (design notes): https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm
- BMX_L documentation: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm
- NHANES tutorials, weighting and variance estimation (below, Useful links).

### 2. Engineering application: certifying a batch of silicon nitride from a handful of bars (NIST JAHANMI2)

**What the data are.** NIST/SEMATECH e-Handbook of Statistical Methods, case study 1.4.2.10 "Ceramic Strength": "The data for this case study were collected by Said Jahanmir of the NIST Ceramics Division in 1996 in connection with a NIST/industry ceramics consortium for strength optimization of ceramic strength". The full study (960 runs) was designed by Lisa Gill and James Filliben (NIST Statistical Engineering Division). The handbook uses the 480 longitudinally ground bars. The material is a bonded silicon nitride (the handbook page has a typo, "bonded Si nitrate"). Factors: lab (8), bar batch (2), table speed, down feed rate, wheel grit (2 levels each, coded −1/+1). Each lab tested 30 bars from each batch.

**Who and why.** Machining (diamond grinding) leaves microcracks at the surface of a ceramic part, and these cracks can control its strength. The NIST Ceramic Machining Consortium asked which grinding conditions give fast material removal without weakening the part. The related NIST report (Quinn, Ives, Jahanmir, NIST SP 996, 2002) gives the setting. Its reference list includes "S. Jahanmir, L. K. Ives, L. Gill, and J. Filliben, 'Effect of Grinding on Strength of a Sintered Reaction Bonded Silicon Nitride,' VDI Berichte 1276 (1996) 603–615" and the 1998 *Interceram* 47(3) version. Those author names and that year match the e-Handbook description, so this is almost certainly the publication behind JAHANMI2. SP 996 says of it: "Ives et al. [3,4] observed fairly consistent strength results for bars prepared by eight machine shops". So the handbook's eight "labs" are very likely eight machine shops. SP 996 also describes the material class (sintered reaction-bonded silicon nitride, SRBSN). It is "in full-scale production for several applications including cam roller followers in a diesel engine and pump valve components for the oil extraction industry"; for the SRBSN it studied, "The manufacturer lists ... the strength as > 700 MPa". Bars were "B" size, 3 mm × 4 mm × 45 mm, four-point flexure per ASTM C1161 (SP 996 describes this for its own bars, and its earlier-phase SRBSN bars came from the same consortium program).

**The surprise NIST found** (case study page 1.4.2.10.3): "There does appear to be a batch effect. The batch 1 responses are centered at 700 while the batch 2 responses are centered at 625. ... This batch effect was completely unexpected by the scientific investigators in this study." Published summary statistics:
- Batch 1: n = 240, mean = 688.9987, sd = 65.5491
- Batch 2: n = 240, mean = 611.1559, sd = 61.8543
- Pooled two-sample t = 13.3806 on 478 df (that test belongs to 1.3; quote it at most as a forward reference)

NIST also concludes that "The batch effect (of approximately 75 to 100 units) on location dominates any lab effects. It is reasonable to treat the labs as homogeneous."

**The acceptance question a lab would ask.** "A new lot of bars (or of ceramic parts) arrives. We can afford to break 5 or 10 specimens. Is the lot's mean flexural strength at least the value we need?" The standard statistical form, used in the NIST e-Handbook (section 7.2.2, "Does the true mean agree with a known standard or assumed mean?"), compares the data with a claimed or specified mean. In confidence-interval language: accept if the **one-sided lower 95% confidence bound** $\bar x - t_{0.95,n-1}\, s/\sqrt n$ is at or above the required value. (The equivalent test is owned by 1.3.) Sample sizes are realistic: ASTM C1161 asks for at least 10 specimens to estimate a mean flexural strength, and 30 if the shape of the strength distribution (Weibull) is to be reported. I took this from secondary copies of the standard. ASTM text is paywalled, so cite it as "ASTM C1161 requires a minimum of 10 specimens for a mean" only after the writer is comfortable with that sourcing, or phrase it as "standards for ceramic flexure testing ask for at least 10 bars".

**The threshold.** No NIST page gives a spec for JAHANMI2. Two honest options:
1. Use the manufacturer's datasheet claim for this class of SRBSN, "> 700 MPa" (SP 996). Both batches fail it: batch 1 sits just below 700 and batch 2 far below. Point out that a datasheet value usually refers to carefully prepared bars, and that grinding damage lowers strength. That is exactly what the consortium was studying.
2. Set an illustrative design requirement, for example "mean strength at least 600 MPa", and say plainly that it is ours. This gives the more interesting result: batch 1 passes with 10 bars most of the time, and batch 2 almost never passes (reference results below).

I recommend option 2 as the worked example, with option 1 mentioned in one sentence.

**Mean vs individual parts (the engineer's follow-up).** A confidence bound on the mean says nothing about the weakest parts, and for brittle ceramics the weak tail is what breaks. Aerospace and composite allowables use **tolerance bounds** instead. NIST Dataplot documentation (citing MIL-HDBK-17): "the B basis value is a 95% lower confidence bound on the tenth percentile of a specified population of measurements"; "the A basis value is a 95% lower confidence bound of the first percentile". The NIST e-Handbook section 7.2.6.3 explains the difference: "Confidence limits are limits within which we expect a given population parameter, such as the mean, to lie. Statistical tolerance limits are limits within which we expect a stated proportion of the population to lie." One paragraph and a pointer only. Tolerance intervals are not owned by this notebook.

Sources:
- NIST/SEMATECH e-Handbook, Ceramic Strength case study: https://www.itl.nist.gov/div898/handbook/eda/section4/eda42a.htm ; Background and Data: https://www.itl.nist.gov/div898/handbook/eda/section4/eda42a1.htm ; Batch effect: https://www.itl.nist.gov/div898/handbook/eda/section4/eda42a3.htm ; Lab effect: https://www.itl.nist.gov/div898/handbook/eda/section4/eda42a4.htm
- Quinn GD, Ives LK, Jahanmir S. *On the Fractographic Analysis of Machining Cracks in Ground Ceramics: A Case Study on Silicon Nitride.* NIST Special Publication 996 (2002): https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication996.pdf
- NIST e-Handbook 7.2.2 (mean vs a standard): https://www.itl.nist.gov/div898/handbook/prc/section2/prc22.htm ; 7.2.6.3 (tolerance intervals): https://www.itl.nist.gov/div898/handbook/prc/section2/prc263.htm
- NIST Dataplot, A-basis and B-basis tolerance values: https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/basistol.htm

### 3. History box: Gosset at Guinness (1908)

Facts verified for the earlier brief and reused here:

- **Who.** William Sealy Gosset (13 June 1876, Canterbury to 16 October 1937, Beaconsfield). He studied mathematics and chemistry at New College, Oxford, joined Arthur Guinness Son & Co. in Dublin as a brewer-chemist in 1899, and spent 1906 to 1907 in Karl Pearson's laboratory at University College London (MacTutor). He later became Head Brewer of Guinness, shortly before his death (Wikipedia).
- **Why small samples.** Brewing and barley experiments gave a handful of observations. The large-sample practice of the time treated the sample standard deviation as if it were the true one. That is fine for hundreds of observations and badly overconfident for four. The paper's introduction names the two difficulties: the random error of the mean, and that the sample is not large enough "to determine what is the law of distribution of individuals."
- **The paper.** "Student" (1908), "The Probable Error of a Mean", *Biometrika* 6(1), 1 to 25, doi:10.1093/biomet/6.1.1. He used $s^2$ with divisor $n$ and showed its mean is $\sigma^2(n-1)/n$, the bias result this notebook owns. His statistic was $z = (\bar x-\mu)/s$; today's $t = z\sqrt{n-1}$. Safe phrasing: "Fisher later rescaled Gosset's z into the t we use today."
- **The card experiment** (Section VI, verbatim): "Before I had succeeded in solving my problem analytically, I had endeavoured to do so empirically. The material used was a correlation table containing the height and left middle finger measurements of 3000 criminals ... The measurements were written out on 3000 pieces of cardboard, which were then very thoroughly shuffled and drawn at random. ... each consecutive set of 4 was taken as a sample, 750 in all". MacTutor calls this an early Monte Carlo study. The notebook replays it on NHANES heights.
- **The pseudonym.** Safe phrasing: "Guinness did not let its scientists publish under their own names, so Gosset signed as 'Student'." The precise reason differs between sources. Do not elaborate.
- The Cushny–Peebles sleep data in the same paper belong to 1.3.

Sources: Student (1908), York retyping: https://www.york.ac.uk/depts/maths/histstat/student.pdf ; MacTutor: https://mathshistory.st-andrews.ac.uk/Biographies/Gosset/ ; Wikipedia: https://en.wikipedia.org/wiki/William_Sealy_Gosset

### Historical note on the method (optional, one or two sentences)

Jerzy Neyman named and formalized the confidence interval and its "the procedure covers the truth in 95% of repetitions" reading in "Outline of a Theory of Statistical Estimation Based on the Classical Theory of Probability", *Phil. Trans. R. Soc. A* 236 (1937), 333 to 380, doi:10.1098/rsta.1937.0005. Gosset in 1908 had the t-distribution but not the confidence-interval concept. If the map's "Cavendish at most a brief aside" is used, one sentence is enough: Cavendish (1798) reported his Earth-density uncertainty as a half-range (±0.38), long before either idea existed. The details are in the old brief, `authoring/briefs/statistics/inferential_statistics.md`.

---

## Data

### `src/statistics/data/nhanes_2021_2023_adults.csv` (6,034 rows, 264 KB)

**Built from** (downloaded 2026-11-27 from `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/`):
- `DEMO_L.xpt` (demographics and design variables: SEQN, RIAGENDR, RIDAGEYR, RIDSTATR, WTMEC2YR, SDMVSTRA, SDMVPSU)
- `BMX_L.xpt` (body measures: BMXHT)
- `BPXO_L.xpt` (oscillometric blood pressure: BPXOSY1, BPXOSY2, BPXOSY3)

**Filters.** Age at screening `RIDAGEYR >= 20`, examined in the MEC (`RIDSTATR == 2`), and at least one of height or systolic BP present. Merged on SEQN. 6,064 examined adults minus 30 with neither measure = 6,034 rows. Height is missing for 37 rows and SBP for 171. **No other exclusions:** the published height tables do not exclude pregnant women (the report excludes them only for weight, BMI and circumferences), and they keep the 86 adults whose height carries the comment "Not straight" (BMIHT = 3). With these filters the counts match the report exactly (2,690 men, 3,307 women).

| column | meaning |
|---|---|
| `seqn` | NHANES respondent sequence number (SEQN) |
| `sex` | `male` / `female` (RIAGENDR 1/2) |
| `age_years` | age in years at screening (RIDAGEYR). **80 means "80 or older"** (top-coded) |
| `height_cm` | standing height, cm, to 0.1 cm (BMXHT) |
| `systolic_bp_mmHg` | mean of the available oscillometric systolic readings (up to 3, taken 60 s apart after 5 min seated rest), mmHg, rounded to 0.1 (BPXOSY1–3). 5,842 of the 5,863 adults with SBP have all three readings |
| `exam_weight` | full-sample 2-year MEC exam weight (WTMEC2YR): the number of US adults this person represents |
| `stratum` | masked variance pseudo-stratum (SDMVSTRA), 15 values (173 to 187) |
| `psu` | masked variance pseudo-PSU within stratum (SDMVPSU), 1 or 2 |

**Reference results, height** (sample sd with `ddof=1`; weighted SE by Taylor linearization with strata and PSUs as above, with-replacement formula; design df = 30 PSUs − 15 strata = 15):

| | men 20+ | women 20+ |
|---|---|---|
| n | 2,690 | 3,307 |
| unweighted mean (cm) | 174.469 | 160.739 |
| sd (cm) | 7.736 | 7.099 |
| SRS standard error $s/\sqrt n$ | 0.149 | 0.123 |
| SRS 95% t-interval ($t_{0.975,n-1}$ = 1.9608 / 1.9607) | (174.177, 174.762) | (160.497, 160.981) |
| SRS 99% t-interval | (174.085, 174.854) | (160.421, 161.057) |
| **weighted mean** (CDC: 175.1 / 161.2) | **175.065** | **161.246** |
| **Taylor SE** (CDC: 0.3 / 0.2) | **0.287** | **0.214** |
| design-based 95% CI, $t_{0.975,15}$ = 2.131 | (174.454, 175.676) | (160.790, 161.703) |
| design effect (Taylor SE / SRS SE)$^2$ | 3.69 | 3.01 |
| skewness / excess kurtosis | −0.12 / 0.12 | −0.04 / 0.10 |
| weighted 5th / 50th / 95th percentile | 162.2 / 175.2 / 187.3 | 149.7 / 161.2 / 172.6 |

The weighted percentiles match Table 7 within 0.1 cm (162.2 / 175.2 / 187.2 and 149.6 / 161.2 / 172.5); the differences come from the percentile definition.

**What changes if we ignore the weights and design (the honest answer).**
1. **The center moves.** Unweighted 174.47 vs weighted 175.07 for men (−0.60 cm), and 160.74 vs 161.25 for women (−0.51 cm). The cause is age oversampling. Share of examined men vs weighted share: 60–69: 24.2% vs 16.0%; 70–79: 16.6% vs 9.6%; 80+: 5.8% vs 3.8%; 20–29: 10.7% vs 17.8%. Mean height by age group, men: 176.7 (20–29), 175.8, 175.9, 174.4, 174.4, 172.4, 170.1 (80+). **Re-weighting only by age group** (unweighted group means times the population age shares) already gives 174.97 for men and 161.08 for women. Most of the gap is age. In this cycle race and ethnicity were *not* oversampled, and their unweighted and weighted shares are within about 2 percentage points of each other.
2. **The width changes.** The SRS standard error is about half the design-based one (0.149 vs 0.287). People in the same county (PSU) are more alike than random strangers, and unequal weights add variance. The NHANES tutorial says SRS variance estimates are "generally too low".
3. **The result.** The SRS 95% interval for men, (174.18, 174.76), **does not contain** the CDC's 175.1, and neither does the one for women. Our interval is too narrow and centered in the wrong place. This is not a failure of the t-interval. It is a failure of its assumption (independent draws from the population with equal chances), and it is the clearest real example the notebook can give of "the assumption fails". The notebook can compute the weighted mean in one line (`np.average(h, weights=w)`), and the Taylor SE in about 8 lines of pandas if the writer wants. Otherwise quote the CDC's SE and give a pointer.

*Suggested framing:* the reader first builds the t-interval as taught, then compares it with the CDC and finds it does not match. Asking "why?" leads to the sample design, and weighting by age recovers most of the gap. Do not teach survey statistics beyond that: one bubble, the age table, and a link to the NHANES tutorials.

**Reference results, systolic blood pressure (optional second variable).** Adults 20+, n = 5,863: unweighted mean 122.93 mmHg (sd 18.08), weighted 121.15 (Taylor SE 0.363). Men: unweighted 125.35, weighted 123.77 (SE 0.361), n = 2,646. Women: 120.94 vs 118.65 (SE 0.487), n = 3,217. **Right-skewed** (skewness 0.94). 29.7% of examined adults have a mean SBP ≥ 130 mmHg (unweighted, and not the CDC hypertension definition). I found **no CDC-published mean SBP** for this cycle to compare with. NCHS Data Brief No. 511 (October 2024, https://www.cdc.gov/nchs/products/databriefs/db511.htm) reports hypertension *prevalence*, 47.7% of adults 18+ per secondary reports. The CDC page timed out for me, so I did not verify that number, and the brief's definition also uses medication data that are not in our file. Recommendation: use SBP only as the skewed population in the simulation (below), not for a published comparison.

**Gosset replay on NHANES heights: checks.** Population = the 2,690 examined men, treated as a finite population with $\mu$ = 174.469 cm and $\sigma$ = 7.734 cm (`ddof=0`). Note this is the *unweighted* sample mean. It is the truth of the experiment, not the US mean.
- **Rounding grid.** 0.1 cm, 388 distinct values, at most 24 men share one value (173.3 cm). There is no digit heaping: last-digit counts run from 236 to 296 for each digit 0 to 9.
- **Ties and s = 0.** P(all 4 values equal) = 7.7 × 10⁻⁸ for a random sample of 4. In 2,000 shuffles × 672 samples (1.34 million samples), zero had s = 0. With Macdonell's 2.54 cm grid this was a real nuisance (about 0.2%). With NHANES it is not. Mention it in one line.
- **Near-normality.** Skewness −0.12, excess kurtosis 0.12.
- **Sample count.** 2,690 men give 672 samples of 4 (2 left over), close to Gosset's 750. Women: 826 samples.
- **Coverage** (seed `np.random.default_rng(1908)`, 2,000 shuffles): $\bar x \pm t_{0.975,3}\,s/2$ (3.182) covers $\mu$ **95.2%** of the time. $\bar x \pm 1.96\,s/2$ (the pre-Gosset practice) covers **85.7%**, against the theoretical 85.5% = $P(|T_3|\le 1.96)$. $\bar x \pm 1.96\,\sigma/2$ with the true $\sigma$ covers **95.0%**. In one shuffle the 672 t-statistics fit $t_3$ (KS p = 0.36) and reject $N(0,1)$ (KS p = 0.004).
- **Do not mix sexes** for the replay. The mixture is wider and not normal-shaped. Use men or women.
- **Skewed counterpart (SBP).** With the 5,863 SBP values as the population (skewness 0.94), t-intervals still cover about 94% for n = 4, 10 and 30. But the misses are lopsided: the interval falls *below* $\mu$ about 4.8% of the time and above it only about 1.1% (n = 4). That shows nicely what skewness does to a symmetric interval.

**DATA_SOURCES entry**

```
### nhanes_2021_2023_adults.csv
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
```

### `src/statistics/data/nist_ceramic_strength.csv` (480 rows, 20 KB)

Built from `JAHANMI2.DAT` (https://www.itl.nist.gov/div898/handbook/datasets/JAHANMI2.DAT), parsed as text (50 header lines, 16 whitespace-separated columns). I kept the columns the notebook can use.

| column | meaning |
|---|---|
| `run_id` | observation id in the full 960-run study (1 to 960; only longitudinally ground runs are present) |
| `lab` | lab (very likely machine shop) 1 to 8 |
| `bar_id` | bar number within lab, 1 to 30 |
| `batch` | bar batch, 1 or 2 |
| `table_speed_coded` | grinding table speed, coded −1 / +1 (levels 0.025 and 0.125) |
| `down_feed_coded` | down feed rate, coded −1 / +1 (levels 0.050 and 0.125) |
| `wheel_grit_coded` | wheel grit size, coded −1 / +1 (levels 150 and 80) |
| `strength_MPa` | four-point flexural strength of the bar, MPa (see unit caveat) |

*Caveats.* (1) **Unit:** the NIST pages say only "units". MPa is my inference: the values (345 to 822, means 611 and 689) match the flexural strengths of SRBSN quoted in MPa in SP 996, and no other unit is plausible. Say "in MPa" in the notebook and note in the DATA_SOURCES entry that NIST does not state it. (2) The −1/+1 to physical-level mapping and the units of speed and feed are not stated by NIST; the level lists above are copied from the handbook. Use the coded columns only. (3) The design is unbalanced across labs: each lab ran only 2 of the 8 factor combinations, 30 bars each. (4) Within a lab, bars alternate between batch 1 and batch 2 by bar number.

**Reference results** (reproduces NIST's published values):

| | batch 1 | batch 2 |
|---|---|---|
| n | 240 | 240 |
| mean (MPa) | 688.999 (NIST: 688.9987) | 611.156 (NIST: 611.1559) |
| sd | 65.549 (NIST: 65.5491) | 61.854 (NIST: 61.8543) |
| 95% t-interval for the mean | (680.66, 697.33) | (603.29, 619.02) |
| one-sided 95% lower bound | 682.01 | 604.56 |
| skewness | −1.35 (long weak tail) | 0.07 |
| min / max | 382.1 / 815.8 | 345.3 / 821.7 |
| share of bars below 600 | 8.3% | 44.6% |
| empirical 10th percentile | 611.7 | 549.5 |
| B-basis (95%/90% normal tolerance bound, k = 1.4339) | 595.0 | 522.5 |
| A-basis (95%/99%, k = 2.5468) | 522.1 | 453.6 |

The k factors come from the noncentral t: `scipy.stats.nct.ppf(0.95, n-1, z_p*sqrt(n))/sqrt(n)`. Shapiro–Wilk rejects normality for both batches (p = 2e-10 and 6e-6), so the A/B values are illustrative. Real allowables would use the Weibull or nonparametric routes.

**A real "handful" from one lab.** Lab 1, batch 1, first 5 bars by run order: 608.781, 689.556, 618.134, 680.203, 726.232 → mean 664.58, sd 49.85, 95% t-interval (602.69, 726.48), one-sided lower bound 617.06. Lab 1, batch 2, first 5: 569.670, 747.541, 612.182, 607.766, 605.380 → mean 628.51, sd 68.67, interval (543.24, 713.77), lower bound 563.04. Note how one strong bar (747.5) lifts the batch-2 mean of 5 above the batch's true 611. First 10 bars: batch 1 lower bound 629.53, batch 2 lower bound 577.90. $t_{0.975,4}$ = 2.776, $t_{0.95,4}$ = 2.132, $t_{0.975,9}$ = 2.262, $t_{0.95,9}$ = 1.833.

**Acceptance simulation** (each batch's 240 bars as the known population; draw n without replacement; seed `np.random.default_rng(1996)`; 20,000 repetitions):

| | P(lower 95% bound ≥ 600) | P(lower 95% bound ≥ 650) |
|---|---|---|
| batch 1 (true mean 689), n = 5 | 0.775 | 0.426 |
| batch 1, n = 10 | 0.947 | 0.585 |
| batch 2 (true mean 611), n = 5 | 0.069 | 0.001 |
| batch 2, n = 10 | 0.117 | 0.000 |

Batch 2's true mean (611) is above 600, yet it is accepted only 7 to 12% of the time. The lower-bound rule protects the buyer and puts the burden of proof on the supplier. Showing that a good batch with a small margin is usually rejected is the engineering lesson: more specimens buy you the ability to accept a good lot.

**Coverage under skewness** (same simulation): for batch 1 (left-skewed) the two-sided 95% t-interval covers 94.4% / 93.2% / 93.3% for n = 3 / 5 / 10, and the **one-sided lower bound sits at or below the true mean only 91.2% / 89.6% / 90.1% of the time instead of 95%**. In acceptance terms the bound overstates the batch about twice as often as promised, because the weak tail is under-represented in a small sample. For batch 2 (symmetric) the two-sided coverage is 95.8 to 96.1%, and the lower bound covers 96.8 to 97.5%. The z-interval with s plugged in covers only 79.5% (batch 1, n = 3) to 93.0% (batch 2, n = 10).

**DATA_SOURCES entry**

```
### nist_ceramic_strength.csv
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
```

### Existing files no longer needed by this topic

`cavendish_1798_density.csv` and `macdonell_1902_criminals.csv` are not used by this brief. They can go, unless the writer keeps one Cavendish sentence, which needs no data.

---

## Images (in `_static/statistics/`)

| file | source | author | license | suggested caption |
|---|---|---|---|---|
| `gosset_1908.jpg` (already present) | https://commons.wikimedia.org/wiki/File:William_Sealy_Gosset.jpg | unknown photographer (from Gosset's obituary, *Annals of Eugenics*) | public domain (as tagged on Commons) | *William Sealy Gosset ("Student") in 1908, the year he published the t-distribution. Source: Wikimedia Commons, public domain.* |
| `inferential_silicon_nitride_valve.jpg` (918×668, new) | https://commons.wikimedia.org/wiki/File:Silicon_nitride_valve.jpg (original: Science Museum Group collection, https://collection.sciencemuseumgroup.org.uk/objects/co8059299/silicon-nitride-valve-inlet-and-exhaust-valves) | unknown author; object by NGK Ceramics Europe S.A., 1996 | CC BY 4.0 | *A silicon nitride engine valve made by NGK Ceramics Europe in 1996, the same year as the NIST strength study. Ceramic parts like this fail from tiny surface flaws, so their strength is certified by breaking test bars. Source: Science Museum Group via Wikimedia Commons, CC BY 4.0.* |
| `inferential_four_point_bend.png` (960×531 PNG render of the SVG, new) | https://commons.wikimedia.org/wiki/File:4-point_bend_simplified.svg | Bob Clemintime | CC BY-SA 4.0 | *Four-point bending test: the bar rests on two lower rollers and is pushed by two upper rollers until it breaks. The flexural strength is the maximum stress at the bottom face at fracture. Source: Bob Clemintime, Wikimedia Commons, CC BY-SA 4.0.* |

No free NHANES photo exists on Wikimedia Commons; I searched for the survey name, the mobile examination center, and the trailers. Figures generated by code are the better choice for NHANES: a histogram of heights by sex, and a bar chart of sample vs population age shares. The old Cavendish images (`cavendish_apparatus_1798.png`, `cavendish_portrait.jpg`) are not needed unless the writer keeps a Cavendish aside.

---

## Useful links (all opened 2026-11-27)

1. **NHANES Tutorials, "Weighting"** (CDC). Why weights exist (oversampling, nonresponse, post-stratification) and which weight to use. It includes a real example where ignoring weights changes a published prevalence (32.1% weighted vs 35.9% unweighted). https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx
2. **NHANES Tutorials, "Variance Estimation"** (CDC). Taylor linearization, masked strata and PSUs, why SRS formulas are "generally too low", and the 15 degrees of freedom. https://wwwn.cdc.gov/nchs/nhanes/tutorials/VarianceEstimation.aspx
3. **Seeing Theory, Frequentist Inference** (Brown University). Interactive confidence-interval demo: watch intervals hit and miss. https://seeing-theory.brown.edu/frequentist-inference/index.html
4. **Penn State STAT 415, Lesson 2: Confidence Intervals for One Mean**, including the t-interval derivation. https://online.stat.psu.edu/stat415/lesson/2
5. **NIST/SEMATECH e-Handbook, Ceramic Strength case study.** The source of the engineering data, with NIST's own exploratory analysis of the batch and lab effects. https://www.itl.nist.gov/div898/handbook/eda/section4/eda42a.htm
6. **SciPy documentation, `scipy.stats.t`** (`ppf`, `interval`). https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html

Also live, for in-text links: the NCHS report PDF (https://www.cdc.gov/nchs/data/series/sr_03/sr03-050.pdf; cdc.gov returns 403 to scripted clients but loads in a browser), the NIST e-Handbook 7.2.6.3 on tolerance intervals, the York retyping of Student (1908), and the MacTutor biography of Gosset.

---

## AI tip ideas

1. **"Why doesn't my interval match the CDC's?"** Prompt: *"I computed a 95% t-interval for the mean height of US men from NHANES 2021–2023 microdata: (174.18, 174.76) cm with n = 2690. The CDC reports 175.1 cm with standard error 0.3. Give possible reasons for the difference and tell me how to check each one."* Look for: survey weights, age oversampling, clustering (design effect), and the design degrees of freedom. Be suspicious of answers that blame rounding, or that claim the CDC "used a z-interval". Check: `np.average(h, weights=w)` gives 175.07; re-weighting by age group alone gives 174.97; the SRS SE (0.149) is about half the published 0.3. Each claim in the answer becomes one line of code.
2. **What does "95% confident" mean, and does it survive a skewed population?** Prompt: *"Is it true that a 95% t-interval contains the true mean 95% of the time even when n = 5 and the data are skewed? If not, which direction does it fail?"* Look for: coverage is a property of the procedure; the t-interval is exact only for normal data; skewness makes misses lopsided. Check: rerun the notebook's coverage simulation on NHANES SBP (misses 4.8% below vs 1.1% above) and on ceramic batch 1 (the one-sided lower bound holds only about 90% of the time). The reader sees which parts of the answer were right.
3. **Acceptance arithmetic.** Prompt: *"Five ceramic bars broke at 569.7, 747.5, 612.2, 607.8 and 605.4 MPa. Our requirement is a mean strength of at least 600 MPa with 95% confidence. Do we accept the lot? Show the lower confidence bound."* Look for: a one-sided bound with $t_{0.95,4}$ = 2.132 (not 1.96, and not the two-sided 2.776). The bound is 563.0, so the lot is not accepted, even though the sample mean (628.5) is above 600. Check: one line with `scipy.stats.t.ppf(0.95, 4)`. Then ask the assistant how many bars it would take to accept a lot whose true mean is 611, and check that against the acceptance simulation (only about 12% with n = 10).

---

## Notes for the writer

- **Ownership.** The one-sample test of a mean against a spec (t-statistic, p-value), and the two-sample batch comparison (t = 13.38), belong to 1.3. Here, phrase acceptance as "does the lower confidence bound clear the requirement?" and point forward. Tolerance intervals and A/B-basis values get one paragraph as "what engineers use for individual parts", with no derivation. The bootstrap belongs to Non-Parametric Statistics. The CLT is recalled in a bubble (owned by 2.5).
- **Population vs sample with NHANES.** There are three different "means": the US mean (unknown; the CDC's 175.1 ± 0.3 is its estimate), the weighted sample mean (175.07), and the unweighted sample mean (174.47). For the Gosset replay the 2,690 men *are* the population and 174.47 is the truth. Say this explicitly, or readers will mix the levels.
- **Choose the main n carefully.** With n = 2,690 the t and z quantiles agree to 3 decimals (1.9608 vs 1.9600). The t-distribution matters for the samples of 4 and for the 5 to 10 ceramic bars, not for the full NHANES sample. That contrast is exactly the point of Gosset's box.
- **Do not present the SRS interval as wrong arithmetic.** It is correct arithmetic under a false assumption. The design-based interval (174.45, 175.68) uses $t_{15}$: 15 degrees of freedom, even though n = 2,690, because the effective information comes from 30 clusters. This surprises engineers, and it deserves one sentence.
- **Age top-coding.** `age_years` = 80 means "80 or older". Use it only for age groups.
- **Height comments.** 86 adults have "Not straight" (BMIHT = 3; for example, posture problems). The CDC keeps them. Excluding them changes the weighted mean by less than 0.01 cm for men and by 0.07 cm for women (161.25 to 161.31). Mention this only if a reader asks about outliers.
- **Pandemic gap.** The DEMO_L notes ask users to be careful about combining this cycle with 2017–March 2020. Do not pool cycles.
- **Ceramic batch 1 is left-skewed** (skewness −1.35, minimum 382 MPa against a median of about 700). This is typical of brittle materials: a few bars with a bad flaw break early. It is the realistic case where the normal-theory interval is optimistic on the side that matters. Show the coverage table; it is the "show the failure" moment of this section.
- **Engineer's questions to pose.** Is 5 bars enough? (Run the acceptance probabilities.) Does it matter which lab broke them? (NIST: the labs are homogeneous enough; the batch dominates.) Would you rather know the mean or the weakest 10%? (B-basis.) If the supplier sends one batch, can bars from another batch certify it? (No. Batch effects were "completely unexpected" even to NIST.)
- **Surprising facts.** Every examined adult stands for about 40,500 Americans. The exam response rate was only about 26%. US men's mean height falls about 6 cm from the 20–29 group to the 80+ group, partly from aging and partly from cohort differences. NIST's own scientists did not expect the batch effect.
- **Not verified (do not state as fact):** the unit of JAHANMI2 strength (MPa is inferred); that JAHANMI2 is exactly the data of Jahanmir, Ives, Gill and Filliben (1996/1998) (strong match, but not stated by NIST); that the handbook's "labs" are machine shops; the exact wording of the ASTM C1161 minimum-specimen rule (secondary sources only); the 47.7% hypertension prevalence of NCHS Data Brief 511 (secondary sources; the CDC page timed out).
