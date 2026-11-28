# Brief: Hypothesis Testing (1.3, `src/statistics/hypothesis_testing.ipynb`)

Two modern threads carry the notebook, and both use real data the reader can recompute:

- **The 2020 Pfizer–BioNTech COVID-19 vaccine trial.** Null and alternative hypotheses, test statistics and p-values on a 2×2 table, one-sided tests, type I and II errors, power and sample size (the trial's own protocol says why it needed 164 cases and about 44,000 people), and multiple testing (interim looks and several endpoints, with a type I error budget of 2.5%).
- **Births and the calendar.** US birth counts are not spread evenly over the week or the day, because inductions and cesareans are scheduled. This gives a chi-square goodness-of-fit test (day of week), chi-square tests of independence (weekend × delivery method; time of day × delivery method, 2024 final data), the gap between a tiny p-value and a meaningful effect when n is 3.6 million, power at the scale of one hospital, and a two-sample versus paired t-test with a hook every reader knows: fewer babies are born on Friday the 13th (and on *martes 13*, Tuesday the 13th, the unlucky day in Spanish-speaking countries).

Historical stories appear only as short history boxes: the lady tasting tea (where the exact test comes from), Student and the Cushny–Peebles sleep data (the first t-test and the case for pairing), Mendel and Fisher (a goodness of fit that is too good), the 1954 Salk trial (why a rare outcome needs a huge trial, a direct contrast with Pfizer), the dead salmon (multiple testing), and the 2016 ASA statement on p-values. Full sourcing for the older stories, with their data files, is in `authoring/briefs/statistics/hypothesis_testing.md`. The key facts are repeated below so this brief stands alone.

---

## Story

### 1. Main thread A: the Pfizer–BioNTech trial, 2020

**What happened.** Trial C4591001 (NCT04368728) randomized people aged 16 and over 1:1 to two doses of BNT162b2 (30 μg, 21 days apart) or saline placebo, observer-blinded. Between July 27 and November 14, 2020, 44,820 people were screened and 43,548 randomized at 152 sites (130 in the US, plus Argentina, Brazil, South Africa, Germany and Turkey). 43,448 received injections: 21,720 vaccine, 21,728 placebo. Published as Polack, F. P. et al. (2020), "Safety and Efficacy of the BNT162b2 mRNA Covid-19 Vaccine", *New England Journal of Medicine* 383, 2603–2615, first online December 10, 2020, doi:10.1056/NEJMoa2034577.

**The primary result (Table 2, verified in the full text).** Among participants without evidence of prior infection, Covid-19 with onset at least 7 days after dose 2:

| Arm | Evaluable N | At risk (n) | Surveillance time (1000 person-years) | Cases |
|---|---|---|---|---|
| BNT162b2 | 18,198 | 17,411 | 2.214 | 8 |
| Placebo | 18,325 | 17,511 | 2.222 | 162 |

Vaccine efficacy 95.0% (95% credible interval 90.3 to 97.6), posterior probability that VE > 30% greater than 0.9999. Including participants with or without prior infection: 9 vs 169 cases, VE 94.6%.

Other numbers from the paper that make good questions:
- Severe Covid-19 after dose 1: 10 cases, 9 placebo and 1 vaccine.
- Between dose 1 and dose 2: 39 vaccine vs 82 placebo cases, VE 52% (95% CI 29.5 to 68.4).
- Table 3 subgroups: age ≥ 75 had 0 vs 5 cases, VE 100.0% with 95% CI −13.1 to 100.0. The paper says the study "was not powered to definitively assess efficacy by subgroup". A good example of "not significant" is not the same as "no effect".

**How the analysis was defined.** VE = 100 × (1 − IRR), where IRR is the ratio of case rates per 1000 person-years (vaccine over placebo). The primary analysis was Bayesian (beta-binomial model, prior Beta(0.700102, 1)). Success required P(VE > 30% | data) > 98.6% at the final analysis, "to compensate for the interim analysis and to control the overall type 1 error rate at 2.5%", and primary and secondary endpoints were tested in sequence "to control the familywise type 1 error rate at 2.5%" (Statistical Analysis section). So the trial reasons in type I error terms even though it reports a Bayesian interval. The notebook stays frequentist and points to Bayesian Analysis for the credible interval.

**The sample-size and power reasoning (protocol, verified in two versions).** Protocol section 9.2 says: "With assumptions of a true VE of 60% … 164 COVID-19 cases will provide 90% power to conclude true VE >30%." The same section gives the enrollment arithmetic: 17,600 evaluable participants per group (21,999 vaccine recipients, 43,998 total), assuming a 1.3% per year illness rate in the placebo group, accrual of 164 cases within 6 months, and 20% non-evaluable. The trial is *event-driven*: it runs until enough cases occur, because the information is in the cases, not in the number of people.

The protocol's decision rule is a simple test statistic the reader can handle: at the final analysis "the first primary objective will have been met if there are 53 or fewer cases observed in the vaccine group out of a total of 164" (case split 53:111, VE 52.3%). The interim boundaries (Table 5 in the original protocol, Table 6 in amendment 20):

| Look | Cases | Success if vaccine cases ≤ (split) | Futility if vaccine cases ≥ (split) |
|---|---|---|---|
| IA1 | 32 | 6 (6:26) | 15 (15:17) |
| IA2 | 62 | 15 (15:47) | 26 (26:36) |
| IA3 | 92 | 25 (25:67) | 35 (35:57) |
| IA4 | 120 | 35 (35:85) | none |
| Final | 164 | 53 (53:111) | none |

Interim success needed P(VE > 30% | data) > 0.995, final success > 0.986.

**What happened in November 2020 (multiple testing in practice).** Pfizer's press release of November 9, 2020: the companies "elected to drop the 32-case interim analysis" after discussions with the FDA and to "conduct the first interim analysis at a minimum of 62 cases". The first interim analysis was run on November 8 with 94 confirmed cases and showed efficacy "above 90%". The final analysis was "planned when a total of 164 confirmed COVID-19 cases have accrued". The published final analysis has 170 cases (8 + 162). Protocol amendment 9 (October 29, 2020) records the change: "For operational reasons, removed the interim analysis planned after accrual of 32 cases."

**Regulatory bar.** The FDA guidance *Development and Licensure of Vaccines to Prevent COVID-19* was issued June 30, 2020. RAPS reported the same day that FDA expected a vaccine to be "at least 50% effective in a placebo-controlled trial". Secondary reports add that the lower confidence bound had to exceed 30%, which matches the protocol's null hypothesis VE ≤ 30%. The paper says the results "greatly exceeded the minimum FDA criteria for authorization". The PDF now at the FDA's address is a later revision without these numbers. Quote the 50% and attribute it to the June 2020 guidance via RAPS. Mention the 30% lower bound as the protocol's success criterion, which is verified.

**Why this is the right main example.** Each concept in 1.3 has a real counterpart here:
- H0: VE ≤ 30% (or, more simply, VE = 0). H1: VE > 30%. One-sided, α = 0.025.
- Test statistic: the number of vaccine-arm cases among all cases. Under H0 and equal follow-up it is binomial, so the p-value is a binomial tail the reader can compute by hand.
- Type I error: authorizing a vaccine with VE ≤ 30%. Type II error: missing a vaccine with VE = 60%. Power is 90%.
- Sample size: from 164 cases back to 44,000 people through the attack rate.
- Multiple testing: five looks at the data plus several endpoints, with one 2.5% error budget.
- The 2×2 table (cases or not, by arm) gives the chi-square test of independence and Fisher's exact test on the same data.

Sources:
- Polack et al. (2020), NEJM 383:2603–2615. Full text in PubMed Central (PMC7745181), retrieved through the Europe PMC API: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7745181/fullTextXML . Article page: https://doi.org/10.1056/NEJMoa2034577 (NEJM blocks automated fetches; opens in a browser). The PMC copy is in the PMC Open Access Subset under NEJM's Covid-19 terms (re-use with acknowledgment, no commercial resale).
- Protocol C4591001, final amendment 20 (15 September 2022), on ClinicalTrials.gov: https://cdn.clinicaltrials.gov/large-docs/28/NCT04368728/Prot_000.pdf (section 9.2.2 on p. 190, Table 6 on p. 214, the "53 or fewer" rule on p. 215, the change log for amendment 9 on p. 8).
- Original protocol as released in 2020 (course copy, McGill BIOS601): https://jhanley.biostat.mcgill.ca/bios601/COVIDvaccineTrials/Pfizer_Clinical_Protocol.pdf (synopsis p. 15, section 9.2 p. 92, Table 5 p. 103, Table 7 p. 104).
- Pfizer press release, November 9, 2020: https://www.pfizer.com/news/press-release/press-release-detail/pfizer-and-biontech-announce-vaccine-candidate-against
- RAPS, "FDA issues COVID-19 vaccine guidance setting 50% efficacy bar", June 30, 2020: https://www.raps.org/resource/fda-issues-covid-19-vaccine-guidance-setting-50-ef.html

### 2. Main thread B: births and the calendar

**The phenomenon.** About a third of US births are by cesarean (32.4% in 2024), and many cesareans and inductions are scheduled. Scheduling follows the working week and the working day, and, it turns out, superstition. So births are not spread uniformly over days of the week or hours of the day. The national counts are so large that every test rejects. The notebook then has to ask how large the effect is, and how many births a single hospital would need to see it.

**Day of week (goodness of fit).** In 2014 the mean number of births per day was about 12,700 on Tuesdays and 7,400 on Sundays (58% of the Tuesday level). A weekend day has 0.61 to 0.68 times the births of a weekday in every year of the SSA file (2000–2014), and 0.67 (2023) and 0.68 (2024) in WONDER.

**Weekend × delivery method (independence), 2024 final data, CDC WONDER.**

| | Vaginal | Cesarean | Unknown |
|---|---|---|---|
| Weekend | 584,939 | 186,826 | 1,227 |
| Weekday | 1,865,580 | 986,565 | 3,797 |

Cesarean share 24.2% on weekends vs 34.6% on weekdays. The column totals match the NCHS final 2024 figures exactly: 3,628,934 births, 1,173,391 cesarean and 2,450,519 vaginal (NCHS FastStats, citing Table 9 of *Births: Final Data for 2024*). The 2023 table is in the same file, with 3,596,017 births.

**Time of day × delivery method, 2024 (independence and goodness of fit).** Cesareans peak from 06:00 to 11:59: they are 45.4% of births from 06:00 to 08:59 and 19.6% from 03:00 to 05:59. Vaginal births are also far from uniform over the day (they peak in the afternoon, probably through inductions; that reason is an inference, not a published finding).

**Friday the 13th (two-sample vs paired t-test).** FiveThirtyEight's Carl Bialik ("Some People Are Too Superstitious To Have A Baby On Friday The 13th", May 2016) compared births on the 13th of each month with the 6th and the 20th (the same weekday one week before and after), using NCHS data for 1994–2003 and Social Security Administration data for 2000–2014. He reported about 800 fewer births than expected on a Friday the 13th. Births dip on the 13th on every weekday, most on Friday and least on weekends. The piece built on Aki Vehtari and Andrew Gelman's Gaussian-process analysis of US births (1969–1988), the model on the cover of *Bayesian Data Analysis*, 3rd edition. They reran it on the 2000–2014 data and found the 13th effect again.

Our recomputation from the SSA file (2000–2014, 25 Fridays the 13th, each paired with the mean of the 6th and 20th of the same month): mean difference −815 births (−6.4%), and all 25 Fridays the 13th fall below their own control. This matches Bialik's "about 800".

The paired design matters. The 13th and its control days rise and fall together with the season and the year (correlation 0.90 to 0.97 for most weekdays). On Wednesdays a two-sample Welch test on the same 25 dates gives p = 0.11, while the paired test gives p ≈ 1e−8. This is Student's 1908 remark about correlation (history box) shown on modern data.

**Why it is a good main example.** The data are public and relatable, and the effect has a clear cause (scheduling). The questions are an engineer's: is it real, how big is it, would one hospital see it, and how many tests did we run before we found it?

Sources:
- FiveThirtyEight data repository, `births` folder (CC BY 4.0): https://github.com/fivethirtyeight/data/tree/master/births . The fivethirtyeight.com article URL now redirects to ABC News. The article text is available as a syndicated reprint at ABC7: https://abc7.com/babies-friday-the-13th-parenting-five-thirty-eight/1337952/ (checked: author, "about 800 fewer", Vehtari and Gelman, effect twice as high as in the 1970s and 1980s).
- Vehtari, A., "Birthdays and time-series decomposition" (case study, Aalto University): https://users.aalto.fi/~ave/casestudies/Birthdays/birthdays.html
- CDC WONDER, Natality 2016–2025 expanded (database D149): https://wonder.cdc.gov/natality-expanded-current.html ; variable definitions: https://wonder.cdc.gov/wonder/help/natality-expanded.html
- NCHS FastStats, births – method of delivery (2024 final): https://www.cdc.gov/nchs/fastats/delivery.htm ; NCHS blog on the final 2024 data (3,628,934 births): https://www.cdc.gov/nchs/blog/posts/2025/07/final-u-s-birth-data-show-a-1-fertility-rate-decrease.html

### 3. History boxes (short; facts verified in the first brief)

**The lady tasting tea (exact test from counting).** At Rothamsted in the early 1920s, Dr. Muriel Bristol, an algologist, told R. A. Fisher she could taste whether milk had been poured before the tea. In *The Design of Experiments* (1935, Ch. II) Fisher designed the test: 8 cups, 4 of each kind, in random order. Under the null hypothesis the chance of naming all four milk-first cups is $1/\binom{8}{4} = 1/70 \approx 0.014$. Three or more right has probability 17/70 ≈ 0.243, so a single mistake already gives no evidence. According to Fisher's daughter and biographer Joan Fisher Box (1978) she got them all right; Fisher's book does not report the result. `fisher_exact([[4,0],[0,4]], alternative="greater")` gives 1/70. This is the same mechanism as Pfizer's test, which conditions on the total number of cases, and it makes a one-paragraph origin story for the p-value. Sources: https://en.wikipedia.org/wiki/Lady_tasting_tea ; Box, *R. A. Fisher: The Life of a Scientist* (1978), p. 134.

**Student and the first t-test (pairing).** In "The probable error of a mean" (*Biometrika* 6, 1908) W. S. Gosset ("Student") analysed extra hours of sleep for 10 patients under two drugs from Cushny and Peebles (*J. Physiol.* 32, 1905; trial at the Michigan Asylum for the Insane, Kalamazoo). Fisher (1925) recomputed t = 4.06 on 9 df. Student noted that the differences vary less than either column "probably due to the different drugs reacting similarly on the same patient", which is the whole argument for the paired test. Student mislabelled the drugs: his columns are L-hyoscyamine and L-hyoscine, not two isomers of hyoscyamine, as Greenwald pointed out to Fisher in 1934. The 1.2 notebook owns the Gosset-at-Guinness story, so here keep only the pairing point and, optionally, the mislabelling. Data: `cushny_peebles_sleep.csv` (paired t = 4.0621, p = 0.0028; unpaired t = 1.86, p = 0.079). Sources: https://www.york.ac.uk/depts/maths/histstat/student.htm ; Senn & Richardson (1994), *Statistics in Medicine* 13, 785–803.

**Mendel's peas, too good to be true (goodness of fit).** In "Has Mendel's work been rediscovered?" (*Annals of Science* 1, 1936) Fisher summed chi-square statistics over Mendel's experiments. For the seven 3:1 experiments the sum is χ² = 2.1389 on 7 df, P(χ² ≥ 2.1389) = 0.95; over all 84 df the probability of a fit this good is about 7 in 100,000. Fisher concluded the data had been adjusted, while blaming an assistant. The question is still debated (Pires & Branco 2010; Radick 2015). This is the twist that a p-value near 1 can be suspicious too. Data: `mendel_pea_f2_counts.csv`. Sources: https://archive.org/details/experimentsinpla00mend ; https://arxiv.org/abs/1104.2975

**The 1954 Salk polio trial (rare outcomes need huge trials).** The placebo-controlled part randomized about 400,000 children: paralytic polio struck 33 of 200,745 vaccinated vs 115 of 201,229 placebo children (16 vs 57 per 100,000; Francis et al. 1955, Table 3). With a base rate of 57 per 100,000, 80% power needs about 31,000 children per arm even for the effect actually seen. Pfizer's placebo group had 162 cases in 2,222 person-years, about 7.3% per year, roughly 5.6 times the 1.3% per year the protocol assumed. That is why 43,000 adults sufficed and the case target was reached in about four months. Data: `salk_polio_1954_placebo_trial.csv`. Sources: https://unl-statistics.github.io/stat349/instructions/methods-papers/1954FieldTrial.html ; https://www.randomservices.org/random/data/Polio.html

**The dead salmon (multiple testing).** Verified against the authors' 2009 poster: Craig M. Bennett, Abigail A. Baird, Michael B. Miller and George L. Wolford put one mature Atlantic salmon ("approximately 18 inches long, weighed 3.8 lbs, and was not alive at the time of scanning") in an fMRI scanner, showed it 15 photos of people in social situations, and "asked" it what emotion each person felt. The voxelwise t-contrast at t(131) > 3.15, p(uncorrected) < 0.001, with a 3-voxel extent threshold found a cluster of 81 mm³ in the brain cavity: "Out of a search volume of 8064 voxels a total of 16 voxels were significant." With false discovery rate (Benjamini–Hochberg) or familywise error control there were "no active voxels, even at relaxed statistical thresholds (p = 0.25)". The poster's introduction notes that a typical fMRI volume has about 130,000 voxels. The poster was presented at Human Brain Mapping 2009 and published in the *Journal of Serendipitous and Unexpected Results* 1(1), 2010. It won the 2012 Ig Nobel Prize in Neuroscience. Sources: poster PDF http://prefrontal.org/files/posters/Bennett-Salmon-2009.pdf ; https://www.scientificamerican.com/blog/scicurious-brain/ignobel-prize-in-neuroscience-the-dead-salmon-study/

**The 2016 ASA statement on p-values.** Wasserstein & Lazar (2016), *The American Statistician* 70(2), 129–133, doi:10.1080/00031305.2016.1154108. Its six principles are verbatim in the first brief. The two the modern data illustrate directly: principle 5 ("a p-value, or statistical significance, does not measure the size of an effect or the importance of a result", shown by births with n = 3.6 million and p effectively zero) and principle 2 (the p-value is not the probability that H0 is true).

### 4. Historical note on the methods

- The chi-square test is Karl Pearson's (1900). Fisher (1922–1924) corrected its degrees of freedom for contingency tables. The history box on Mendel shows Fisher using it.
- Bonferroni's inequality dates from 1936. The false discovery rate is much younger: Benjamini & Hochberg (1995), the method the salmon poster used. A two-line note in the notebook: FDR control was invented for exactly the situation of genomics and brain imaging, where thousands of tests are routine.
- Group-sequential designs (interim looks with adjusted boundaries) come from Armitage, Pocock (1977) and O'Brien & Fleming (1979). Pfizer's boundaries are Bayesian-flavoured but serve the same purpose. Only mention names and dates in a sentence; they were not re-verified in primary sources here.

---

## Data

Four new files in `src/statistics/data/` (all under 210 KB). The history boxes can reuse the existing `cushny_peebles_sleep.csv`, `mendel_pea_f2_counts.csv`, `mendel_pea_dihybrid_counts.csv`, `salk_polio_1954_placebo_trial.csv` (documented in the first brief and in `DATA_SOURCES.md`).

### `pfizer_bnt162b2_2020_efficacy.csv` (4 rows)
Columns: `population` (`no_prior_infection` = primary endpoint population, `with_or_without_prior_infection`), `arm` (`BNT162b2`, `placebo`), `evaluable_n` (participants in the evaluable efficacy population), `at_risk_n` (participants at risk for the endpoint), `surveillance_time_1000_person_years`, `covid19_cases` (confirmed Covid-19 with onset ≥ 7 days after dose 2). Transcribed from Table 2 of Polack et al. (2020). The first two rows were also checked against Table 3, "Overall".

### `us_births_2000_2014_ssa_daily.csv` (5,479 rows, one per day)
Columns: `date` (ISO), `year`, `month`, `day_of_month`, `day_of_week` (1 = Monday … 7 = Sunday, checked against the calendar for every row), `day_name`, `births` (number of US births that day, SSA). From FiveThirtyEight's `US_births_2000-2014_SSA.csv`, with `date_of_month` renamed to `day_of_month` and `date` and `day_name` added.

### `us_births_2023_2024_weekend_delivery.csv` (12 rows)
Columns: `year` (2023, 2024), `day_type` (`weekend`, `weekday`), `delivery_method` (`vaginal`, `cesarean`, `unknown`), `births`. CDC WONDER Natality 2016–2025 expanded (D149), grouped by Weekday (V26) and Delivery Method (V31), one query per year, retrieved 2026-11-27 through the WONDER API.

### `us_births_2024_time_of_day_delivery.csv` (27 rows)
Columns: `year` (2024), `time_block` (`00:00-02:59` … `21:00-23:59`, or `unknown`), `block_start_hour` (0, 3, …, 21; empty for unknown), `delivery_method` (`vaginal`, `cesarean`, `unknown`), `births`. Same source, grouped by Time of Day (V44) and Delivery Method (V31).

### Licenses
- FiveThirtyEight data: CC BY 4.0 (repository README: "Unless otherwise noted, our data sets are available under the Creative Commons Attribution 4.0 International License"). Attribute FiveThirtyEight; the underlying counts are from the US Social Security Administration.
- CDC WONDER natality: US federal government data (public domain), used under the WONDER data use restrictions (statistical use only, no attempt to identify individuals, rules on small sub-national counts). The files here are national totals with no small cells. Cite as WONDER suggests (citation text in the DATA_SOURCES entry).
- Pfizer counts: facts transcribed from a published table; not copyrightable. Cite the paper.

### Reference results

Computed with the repo `.venv` (scipy 1.18.1, statsmodels 0.15.0, pandas 3.1.1). Use these to check the notebook.

**Pfizer, primary endpoint (8 vs 162).**
- VE from rates per person-time: 1 − (8/2.214)/(162/2.222) = **0.9504** (paper: 95.0%). From risks with evaluable N: 0.9503.
- Conditional binomial test. Given 170 cases, vaccine-arm cases X ~ Bin(170, θ) with θ = r(1 − VE)/(r(1 − VE) + 1), r = 2.214/2.222.
  - H0 VE = 0: θ = 0.4991, P(X ≤ 8) = **1.36e−38**.
  - H0 VE = 30%: θ = 0.4109, P(X ≤ 8) = **7.56e−28**. `scipy.stats.binomtest(8, 170, θ, alternative="less")` gives the same values.
- Exact (Clopper–Pearson) 95% CI for θ, mapped to VE: **90.0% to 97.9%**. This matches the 95% CI printed in the paper's Table 3, "Overall" row (90.0–97.9), exactly. The Bayesian credible interval in Table 2 is 90.3–97.6.
- 2×2 table [[8, 18190], [162, 18163]] (cases, non-cases by arm, evaluable N): chi-square without continuity correction χ² = **139.09**, p = 4.2e−32; with Yates χ² = 137.28, p = 1.0e−31. Two-proportion z = −11.79. Fisher's exact p = 1.7e−38 (odds ratio 0.049).
- Severe cases 1 vs 9: exact binomial test against 1/2, two-sided p = **0.0215**. Dose 1 to dose 2, 39 vs 82: p = 1.2e−4; crude VE 1 − 39/82 = 52.4% (paper 52%).

**Pfizer design (1:1 and equal follow-up, so θ = (1 − VE)/(2 − VE)).**
- Final rule "≤ 53 of 164", final look alone: P(X ≤ 53) = **0.0122** at VE = 30% and **0.874** at VE = 60% (0.427 at 50%, 0.997 at 70%). The protocol's Table 7 prints 0.021 and 0.866 for this column. Close, but not reproduced exactly (the protocol's calculation is Bayesian and its details are not given). Do not claim an exact match.
- Fixed design without interim looks, exact one-sided binomial test at α = 0.025: the critical value at 164 cases is k ≤ 54 (size 0.0185), with power 0.905 at VE = 60%. The smallest number of cases giving 90% power is **154** (reject if ≤ 51). The protocol's 164 pays for the interim looks.
- Whole sequential design, simulated with 400,000 trials (seed 1) using the boundaries 6/32, 15/62, 25/92, 35/120, 53/164: P(declare success) = **0.022** when VE = 30% (type I error within the 2.5% budget) and **0.885** when VE = 60% (about the stated 90% power).
- **Peeking without adjustment**: testing at one-sided 0.025 at every look (critical values 7, 17, 28, 38, 54) gives an overall type I error of **0.056**, more than double. This is the multiple-testing lesson on real numbers.
- Enrollment arithmetic: 17,600 per arm × 1.3%/year × 0.5 year × (1 + 0.4) ≈ **160 expected cases**, i.e. the protocol's 164. Observed placebo rate: 162/2.222 = 72.9 cases per 1000 person-years.

**Births: goodness of fit, day of week, 2014 (SSA).**
- Births by weekday (Mon–Sun): 617,375; 661,677; 648,629; 633,436; 629,899; 434,881; 384,635. 2014 had 53 Wednesdays and 52 of every other weekday.
- Mean per day: 11,873; 12,725; 12,238; 12,181; 12,113; 8,363; 7,397.
- Chi-square against expected counts proportional to the number of days of each weekday: χ² = **131,891** on 6 df. p underflows to 0.0. Against naive equal thirds-of-sevenths: χ² = 134,397.
- 2000: χ² = 111,749; 2007: χ² = 171,107.

**Births: independence, WONDER.**
- Weekend × delivery (unknown dropped), 2024: χ² = **29,905** on 1 df, φ (Cramér's V) = **0.091**. Cesarean share 0.2421 weekend vs 0.3459 weekday, risk ratio 0.700. 2023: χ² = 29,282, φ = 0.090, shares 0.2422 vs 0.3453.
- Weekend share against the calendar (goodness of fit with 2 cells). In 2024, 104 of 366 days were weekend days: observed 772,992 vs expected 1,031,173, χ² = 90,302. In 2023, 105 of 365: χ² = 97,105. Per-day weekend/weekday ratio 0.682 (2024) and 0.671 (2023).
- Time of day × delivery (8 × 2, unknowns dropped), 2024: χ² = **138,416** on 7 df, Cramér's V = **0.195**. Cesarean share by block: 0.209, 0.196, 0.454, 0.428, 0.381, 0.292, 0.266, 0.248.
- Goodness of fit, uniform over the 8 three-hour blocks, 2024: vaginal χ² = 32,799; cesarean χ² = 232,781; all births χ² = 129,290 (shares 0.095, 0.091, 0.135, 0.151, 0.158, 0.141, 0.120, 0.109).

**Births: power at hospital scale (simulation, seed 0, 4,000 replicates).**
- Detecting the weekend cesarean difference (0.242 vs 0.346, chi-square at 0.05) with N births per year: power 0.13 (100), 0.24 (200), 0.35 (300), 0.53 (500), 0.85 (1,000). Analytic (`NormalIndPower`, Cohen's h = 0.229, weekend:weekday ratio 0.27): about **896 births** for 80% power.
- Detecting the 2014 day-of-week pattern with a 7-cell goodness of fit from N births: power 0.12 (50), 0.20 (100), 0.32 (150), 0.45 (200), 0.77 (365).

**Births: the 13th, paired (mean of the 6th and 20th of the same month) vs two-sample (Welch on the same dates), SSA 2000–2014.**

| 13th falls on | n | mean diff | % | corr | paired t | paired p | Welch t | Welch p | 13th lower |
|---|---|---|---|---|---|---|---|---|---|
| Monday | 24 | −206 | −1.39 | 0.31 | −1.27 | 0.22 | −1.07 | 0.29 | 19/24 |
| Tuesday | 26 | −330 | −2.49 | 0.82 | −5.51 | 9.9e−6 | −2.33 | 0.024 | 24/26 |
| Wednesday | 25 | −363 | −2.76 | 0.965 | −8.54 | 9.8e−9 | −1.62 | **0.11** | 24/25 |
| Thursday | 28 | −473 | −3.61 | 0.96 | −12.09 | 2.1e−12 | −2.37 | 0.022 | 28/28 |
| Friday | 25 | −815 | −6.38 | 0.90 | −15.29 | 7.2e−14 | −4.95 | 9.6e−6 | 25/25 |
| Saturday | 25 | −49 | −0.59 | 0.96 | −1.80 | 0.085 | −0.40 | 0.69 | 16/25 |
| Sunday | 27 | −109 | −1.48 | 0.93 | −3.68 | 0.0011 | −1.04 | 0.30 | 19/27 |

- Friday: SD of differences 266.7, d_z = −3.06; Wilcoxon signed-rank p = 6.0e−8 (all 25 negative). Friday the 13th (n = 25, mean 11,950) vs all other Fridays (n = 757, mean 12,618), Welch: t = −5.49, p = 6.5e−6.
- Seven weekday tests at once: Bonferroni threshold 0.05/7 = 0.0071 keeps Tue, Wed, Thu, Fri and Sun and drops Mon and Sat. A small, real family of tests.
- Power of the paired design (σ_d ≈ 267, control ≈ 12,770 births): a 1% drop needs about 36 pairs for 80% power; with 25 pairs the power is 0.63. A 2% drop needs about 11 pairs.

---

## DATA_SOURCES entry

```
## pfizer_bnt162b2_2020_efficacy.csv
- Origin: Polack, F. P. et al. (2020). Safety and Efficacy of the BNT162b2 mRNA Covid-19 Vaccine. New England Journal of Medicine 383, 2603-2615. doi:10.1056/NEJMoa2034577. Table 2 (efficacy at least 7 days after dose 2). Full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC7745181/
- Institution: trial C4591001 (NCT04368728), sponsored by BioNTech and Pfizer.
- License: factual counts transcribed from a published table (not subject to copyright). Cite the article.
- Columns: population (no_prior_infection = primary efficacy population without evidence of prior SARS-CoV-2 infection; with_or_without_prior_infection); arm (BNT162b2, placebo); evaluable_n (participants in the evaluable efficacy population); at_risk_n (participants at risk for the end point); surveillance_time_1000_person_years (total follow-up from 7 days after dose 2, in thousands of person-years); covid19_cases (confirmed Covid-19 cases with onset at least 7 days after dose 2).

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
```

---

## Images

Downloaded into `_static/statistics/`.

1. `hypothesis_testing_first_covid_vaccine_vial.jpg` (960×540)
   - Source: https://commons.wikimedia.org/wiki/File:Vial_and_syringe_used_for_first_COVID-19_vaccination.jpg
   - Author: The wub (own work, photographed 5 January 2024 in the Science Museum, London, exhibition "Injecting Hope: The race for a COVID-19 vaccine").
   - License: CC BY-SA 4.0.
   - Suggested caption: *The vial and syringe used for the first Pfizer–BioNTech vaccination outside a trial, given to Margaret Keenan, aged 90, at University Hospital Coventry on 8 December 2020. Science Museum, London. Photo: The wub, CC BY-SA 4.0, via Wikimedia Commons.*
   - Public-domain alternative (not downloaded): vials at Walter Reed, 14 December 2020, US Department of Defense, https://commons.wikimedia.org/wiki/File:Pfizer-BioNTech_COVID-19_vaccine_(2020)_G.jpg

2. `hypothesis_testing_atlantic_salmon.jpg` (960×367, converted from PNG)
   - Source: https://commons.wikimedia.org/wiki/File:Craig_Brook_NFH_Atlantic_salmon_male.png (original: https://www.fws.gov/media/salmo-salar-male-cbnfh-usfwsjpg)
   - Author: US Fish and Wildlife Service. License: public domain (US federal work).
   - Suggested caption: *A male Atlantic salmon (Salmo salar), the species scanned in the 2009 "dead salmon" fMRI study. Craig Brook National Fish Hatchery, Maine. US Fish and Wildlife Service, public domain.*
   - Note: this is not the salmon from the study. The caption must not imply it is.

Already in `_static/statistics/` for the history boxes (documented in the first brief): `hypothesis_testing_fisher_and_student.jpg` (public domain), `hypothesis_testing_cushny_portrait.jpg` (CC BY 4.0, Wellcome Collection), `hypothesis_testing_mendel_portrait.jpg` (public domain). Use at most one of these; the history boxes are short.

No image for the births thread; the notebook's own plots (births by weekday, cesarean share by hour, the paired 13th-vs-control lines) are the right figures.

---

## Useful links

All checked live on 2026-11-27. NEJM and Taylor & Francis block scripted requests but open in a browser.

1. **Polack et al. (2020), the Pfizer–BioNTech trial**, free full text in PubMed Central: https://pmc.ncbi.nlm.nih.gov/articles/PMC7745181/ . Table 2 and the Statistical Analysis paragraph are short and readable. The protocol (section 9.2, "Sample Size Determination") is at https://cdn.clinicaltrials.gov/large-docs/28/NCT04368728/Prot_000.pdf for readers who want to see a real power calculation.
2. **Aki Vehtari, "Birthdays and time-series decomposition"** (Aalto University): https://users.aalto.fi/~ave/casestudies/Birthdays/birthdays.html . The same births data analysed with a full model; shows the 13th, holidays and weekday effects together.
3. **StatQuest, "Statistical Power, Clearly Explained!!!"** (Josh Starmer): https://www.youtube.com/watch?v=Rsc5znwR5FA ; and "p-values: What they are and how to interpret them": https://www.youtube.com/watch?v=vemZtEM63GY
4. **Seeing Theory, Frequentist Inference** (Brown University; interactive p-values and confidence intervals): https://seeing-theory.brown.edu/frequentist-inference/index.html
5. **Wasserstein & Lazar (2016), the ASA statement on p-values** (open access): https://doi.org/10.1080/00031305.2016.1154108
6. **statsmodels, power and multiple testing** (`TTestPower`, `NormalIndPower`, `multipletests`): https://www.statsmodels.org/stable/stats.html

Also good for an aside: xkcd 882 "Significant" (https://xkcd.com/882/, CC BY-NC 2.5: link, do not embed), and the salmon poster itself (http://prefrontal.org/files/posters/Bennett-Salmon-2009.pdf, one page).

---

## AI tip ideas

1. **Derive the test the vaccine trial used, then check it.** Prompt: "In a 1:1 vaccine trial with 170 cases, 8 in the vaccine arm, explain why the number of vaccine-arm cases given the total is binomial, and write its success probability as a function of vaccine efficacy and the ratio of follow-up times." What to look for: θ = r(1 − VE)/(r(1 − VE) + 1), and an argument through Poisson counts (or conditioning). Check: `binomtest(8, 170, θ)` with VE = 0.3, and invert the Clopper–Pearson interval for θ. If the derivation is right the reader gets 90.0% to 97.9%, the interval printed in the NEJM paper's Table 3. A wrong θ (for example forgetting r, or writing 1 − VE) gives a visibly different interval.

2. **Ask what peeking does to α.** Prompt: "If I test my data at one-sided α = 0.025 after 32, 62, 92, 120 and 164 events, what is my overall chance of a false positive?" Assistants often answer with 1 − 0.975⁵ ≈ 0.12, which assumes independent looks. The looks are nested and strongly correlated. Check with the notebook's simulation: 0.056 for naive peeking, and 0.022 with the protocol's boundaries. The follow-up question is why the true value lies between 0.025 and 0.12.

3. **Ask which test fits the Wednesday-the-13th data.** Prompt: "I have births on 25 Wednesdays the 13th and, for each, the average of the Wednesdays one week before and after. Two-sample or paired t-test, and why?" Then run both: Welch p = 0.11, paired p ≈ 1e−8. Ask the assistant to predict the change before running the code, and verify the reason with `np.corrcoef` (0.965) and the SD of the differences (213) against the SD of the 13ths (777). Optional extension: ask for the sample size needed to detect a 1% drop and compare with `TTestPower` (about 36 pairs).

---

## Notes for the writer

- **Suggested arc.** (1) Is 8 cases against 162 a real difference or luck? Build H0, the test statistic and the p-value from the conditional binomial, with the tea box as the origin of the idea. (2) Errors and power: the protocol's 90% at VE = 60%, the 164 cases and the attack-rate arithmetic; Salk box for the contrast. (3) Multiple testing: Pfizer's interim looks (0.056 vs 0.022), the salmon box, a pure-noise simulation with Bonferroni and Benjamini–Hochberg. (4) Births: goodness of fit and independence with chi-square, then "p = 0 but how big?" with Cramér's V and the hospital-scale power curve. (5) t-tests: the 13th, two-sample then paired, with the Student box. The order can change, but each concept should land on real data.
- **One-sided tests.** Pfizer's α is one-sided 0.025. SciPy's default is two-sided. State the alternative every time.
- **p underflows to 0.** With national birth counts `chi2_contingency` returns p = 0.0. Say that this means "smaller than about 1e−300", not literally zero, and move the reader to effect size (ASA principle 5). The same applies to Pfizer's 1e−38.
- **Goodness-of-fit expected counts must follow the calendar.** 2014 has 53 Wednesdays; 2023 has 53 Sundays; 2024 is a leap year with 53 Mondays and Tuesdays. Expected counts proportional to the number of days of each kind, not 1/7 each. It changes χ² only a little here, but it is the habit an engineer needs.
- **Unknown categories.** WONDER has "unknown or not stated" delivery method (about 0.1%) and time of day (540 births). Drop them for the tests and say so.
- **WONDER's "weekend".** The WONDER help lists only "Weekend(1); Weekday(2)" without defining them. Saturday and Sunday is the obvious reading, and the per-day ratios agree with the SSA weekday pattern, but the help page does not state it.
- **SSA vs NCHS.** The SSA daily file is about 2% above NCHS registered births for 2000–2003 (both files are in the FiveThirtyEight repo; the reason is not documented there). Within-file comparisons such as the 13th vs the 6th and 20th are unaffected. Do not compare SSA totals with NCHS totals.
- **The 13th: holidays and design.** Bialik excluded months where the 6th, 13th or 20th was a major holiday. These comparison days rarely meet one, so our numbers do not exclude any. A Good Friday can fall on the 6th or 13th (13 April 2001; 6 April 2007). Mention it as a possible confounder rather than analysing it.
- **A fun anomaly.** Tuesday 6 June 2006 (06/06/06) has 11,661 births, well below the two Tuesdays around it (12,683 on the 13th and 14,021 on the 20th). An exercise can ask the reader to find the most unusual day in the file and explain it.
- **Avoid a day-of-month scan as the multiple-testing example.** I tried testing all 31 days of the month against same-weekday baselines: 18 of 31 came out at p < 0.05 and 15 survived Bonferroni. Holidays (Jan 1, Jul 4, Dec 24–26, Thanksgiving) and the choice of baseline create real but uninteresting effects. That is a fine warning about forking paths in an exercise, but it is a poor clean demonstration. Use Pfizer's interim looks and a pure-noise simulation for the method, and the seven-weekday family for a small real example.
- **Vaccine efficacy uses person-time.** VE = 1 − IRR with surveillance time. With almost equal follow-up in both arms, risks with evaluable N give the same 95.0%. Say why both work here and when they would not.
- **Credible vs confidence interval.** The paper's headline interval (90.3–97.6) is Bayesian. The notebook's frequentist interval (90.0–97.9) matches the paper's Table 3. Point to Bayesian Analysis for the difference; do not teach it here.
- **Power of a subgroup.** Age ≥ 75: 0 vs 5 cases, VE CI −13.1% to 100%. Good for type II error: a non-significant result in a tiny subgroup is not evidence that the vaccine fails there.
- **Questions an engineer would ask.** Would a hospital with 300 births a year notice the weekend cesarean gap? Power 0.35, so usually not. How many cases would Pfizer have needed if the true VE were 50%? Is a 6% Friday-the-13th dip important for staffing? (Roughly 800 births nationally, a few per large hospital.) What if cases were not independent, for example household clusters? What if the attack rate had been 0.5%/year (trial length)?
- **Ownership.** The t-distribution, standard error and confidence intervals are owned by 1.2: recall them in a sentence. Binomial and hypergeometric distributions are owned by 2.4: use them and point there. Wilcoxon and sign tests are only a pointer to Non-Parametric Statistics. Bayesian credible intervals belong to Bayesian Analysis. NHANES belongs to 1.2 and is not used here. The daily births series is also a natural dataset for Time Series (Seasonal Decomposition). If that section wants it, it should cross-reference 1.3 or take the 1969–1988 Vehtari–Gelman data instead.
- **Old data files.** `cushny_peebles_sleep.csv`, `mendel_pea_*.csv` and `salk_polio_1954_placebo_trial.csv` stay in `data/` and serve the history boxes (one short computation each at most). Their reference results are in the first brief.

## Could not verify

- The text of the FiveThirtyEight article on its original site (the URL redirects to ABC News). The facts quoted above come from the ABC7 syndicated reprint. The holiday-exclusion rule was reported in a search summary of the methodology note that I could not open; treat it as likely, not verified.
- The 30% lower-bound requirement in the June 2020 FDA guidance. The 50% figure is verified (RAPS, June 30, 2020); the FDA URL now serves a later revision without the numbers. The 30% threshold is verified as the protocol's own success criterion.
- The exact probabilities in the protocol's Table 7 (0.021 and 0.866) are not reproduced by a plain binomial calculation (0.012 and 0.874). The protocol's method is Bayesian and its details are not given.
- WONDER's definition of "weekend" (assumed Saturday and Sunday).
- The historical-method dates in section 4 (Pearson 1900, Fisher 1922, Bonferroni 1936, Pocock 1977, O'Brien–Fleming 1979) are standard but were not re-checked in primary sources.
