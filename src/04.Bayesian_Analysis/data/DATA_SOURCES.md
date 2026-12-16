# Data sources: Bayesian Analysis

## challenger_oring_flights.csv (4.4 Markov Chain Monte Carlo)
- Origin: UCI Machine Learning Repository, "Challenger USA Space Shuttle O-Ring", https://archive.ics.uci.edu/dataset/92/challenger+usa+space+shuttle+o+ring (file `o-ring-erosion-or-blowby.data`). Downloaded 2026-12-14.
- Author/institution: donated by David Draper (UCLA), 1993; data from the 23 pre-Challenger shuttle flights as analysed by Dalal, Fowlkes and Hoadley (1989, JASA 84, 945-957), from the Rogers Commission report (1986).
- License: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Processing: whitespace file converted to CSV, columns reordered; values unchanged. The UCI "erosion only" variant differs only in flight 21 (0 instead of 2); we keep "erosion or blowby" (thermal distress), the variable used by Dalal et al.
- Columns: `flight_order` (temporal order of the flight, 1-23, launches 1981-1986); `launch_temperature_F` (temperature at launch, °F); `leak_check_pressure_psi` (pressure of the field-joint leak check, psi: 50, 100 or 200); `field_joints_at_risk` (always 6: three field joints per booster, two boosters); `field_joints_with_distress` (number of the 6 primary O-rings with erosion or blowby).

## usd_exchange_rates_daily.csv (shared copy from 05.Time_Series)
- Origin: Federal Reserve Board H.10 via FRED, DEXUSEU https://fred.stlouisfed.org/series/DEXUSEU and DTWEXBGS https://fred.stlouisfed.org/series/DTWEXBGS. Downloaded 2026-12-09.
- Author/institution: Board of Governors of the Federal Reserve System. License: public domain (U.S. government work).
- Columns: `date`; `usd_per_eur` (U.S. dollars per euro, noon buying rate in New York); `broad_dollar_index_jan2006_eq_100` (nominal broad dollar index, Jan 2006 = 100).
- Coverage: 1999-01-04 to 2026-12-04. `usd_per_eur` empty on 283 holidays; broad index empty before 2006-01-02. Drop missing rows before computing returns.

## oregon_motor_carrier_crashes.csv (4.3 Conjugate Priors)
- Origin: FMCSA open data on data.transportation.gov: "SMS Input - Motor Carrier Census Information" https://data.transportation.gov/d/kjg3-diqy and "Crash File" https://data.transportation.gov/d/aayw-vxb3 (Socrata API). Downloaded 2026-12-14.
- Author/institution: U.S. DOT, Federal Motor Carrier Safety Administration (MCMIS). License: public domain (U.S. government work, DOT open data).
- Processing: census filtered to carriers with physical address in Oregon, `authorized_for_hire = true`, 5 to 100 power units (1,367 carriers). Crash records with `report_date` from 2022-01-01 to 2023-12-31 counted per `dot_number` (0 when none). Names, addresses and contact fields dropped.
- Columns: `dot_number` (USDOT carrier number); `power_units` (trucks/tractors on the carrier's current census registration); `drivers` (drivers on census); `recent_mileage_miles` (self-reported annual vehicle miles, may be 0 or stale); `recent_mileage_year` (year of that mileage, 0 when missing); `crashes_2022_2023` (FMCSA-reportable crash records for the carrier in 2022-2023: tow-away, injury or fatality crashes).
- Caveats: fleet size is the 2026 census value, not the 2022-2023 value. The crash file has one record per involved carrier vehicle, so a crash with two of the carrier's trucks counts twice (rare).

## nrc_component_failure_rates_2020.csv (4.3 Conjugate Priors)
- Origin: Ma, Wierman, Kvarfordt, *Industry-Average Performance for Components and Initiating Events at U.S. Commercial Nuclear Power Plants: 2020 Update*, INL/EXT-21-65055 (Nov 2021), Table of component unreliability (pp. 9 and 14 of the PDF), https://nrcoe.inl.gov/publicdocs/AvgPerf/AvgPara2020.pdf ; OSTI record https://www.osti.gov/biblio/1847110.
- Author/institution: Idaho National Laboratory for the U.S. Nuclear Regulatory Commission. License: U.S. government-sponsored report released for unlimited public distribution (OSTI); facts transcribed by hand, nine rows.
- Columns: `component_code`, `description`; `failures` (events observed 2006-2020); `exposure` with `exposure_unit` (demands or operating hours, fleet total); `n_components`; `distribution` (Beta for per-demand probability, Gamma for per-hour rate); `prior_method` (JNID/IL = Jeffreys noninformative prior updated with industry data, so alpha = failures + 0.5 and beta = exposure; EB/PL/KS = empirical Bayes across plants); `mean`, `alpha`, `beta` (published industry-average distribution; Gamma beta in hours, Beta beta = demands - failures + 0.5 for JNID rows).

## sba504_chargeoffs_by_state_fy.csv (4.1 Bayes' Theorem as Inference, 4.2 Priors and Posteriors)
- Origin: U.S. Small Business Administration, "7(a) & 504 FOIA" dataset, https://data.sba.gov/dataset/7a-504-foia, file `FOIA_504_FY2010_Present_asof_260930.csv` (loan-level, data as of 2026-09-30). Data dictionary: https://data.sba.gov/sites/default/files/uploaded_resources/7a_504_foia_data_dictionary.xlsx. Downloaded 2026-12-14.
- Author/institution: U.S. Small Business Administration. License: U.S. Government Works (public domain), as listed on the dataset page.
- Processing: kept funded loans only (`LoanStatus` in EXEMPT, PIF, CHGOFF; dropped CANCLD, NOT FUNDED, CLOSED); aggregated by approval fiscal year and borrower state. No borrower names or addresses kept. EXEMPT means disbursed and still outstanding (status withheld under FOIA Exemption 4), so it can include loans that are delinquent but not yet charged off.
- Columns: `approval_fiscal_year` (federal fiscal year of SBA approval, Oct-Sep, 2010-2026); `borrower_state` (two-letter state or territory code); `loans_funded` (number of disbursed 504 loans); `loans_charged_off` (number with status CHGOFF as of 2026-09-30); `gross_approval_usd` (sum of SBA-approved amount, US dollars); `gross_chargeoff_usd` (sum of gross charge-off amount, US dollars).

## fremtpl2_fullyear_claim_counts.csv and fremtpl2_fullyear_claim_counts_by_age.csv (4.5 Bayesian Model Selection)
- Origin: `freMTPL2freq`, French motor third-party liability portfolio (678,013 policies, mostly one year of observation, a French insurer, years not disclosed). Downloaded 2026-12-14 from OpenML dataset 41214, https://www.openml.org/d/41214 (ARFF file https://openml.org/data/v1/download/20649148/freMTPL2freq.arff). Upstream: R package CASdatasets, C. Dutang and A. Charpentier, https://github.com/dutangc/CASdatasets; associated with *Computational Actuarial Science with R* (A. Charpentier, ed., CRC, 2014).
- License: OpenML lists CC0; the upstream CASdatasets package is GPL (>= 2). Both allow redistribution; cite Dutang and Charpentier.
- Processing: kept policies with `Exposure == 1` (exactly one policy-year, 168,125 policies) so counts need no exposure offset; tabulated `ClaimNb`. The by-age file bands `DrivAge` into 18-25, 26-35, 36-50, 51-65, 66+.
- Columns: `claims_per_year` (number of claims filed by a policy in its one year of cover); `n_policies` (number of policies with that count); `driver_age_band` (age of the driver in years, by-age file only).
- Caveat: one policy (driver age 51-65) has 11 claims in a year, almost surely a data artefact or fleet-like contract; results should be shown with and without it.

## british_coal_mining_disasters_1851_1962.csv (4.5 Bayesian Model Selection)
- Origin: dates of 191 British coal-mining explosions killing 10 or more men, 15 March 1851 to 22 March 1962, from R. G. Jarrett, "A note on the intervals between coal-mining disasters", *Biometrika* 66 (1979) 191-193 (correcting Maguire, Pearson and Wynn, *Biometrika* 39, 1952). Taken from R package `boot`, dataset `coal` (decimal-year dates), via https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/boot/coal.csv ; aggregated to counts per calendar year (zeros filled).
- License: `boot` is distributed under license "Unlimited" (CRAN); the counts are historical facts.
- Columns: `year` (calendar year, 1851-1962); `disasters` (number of explosions with 10 or more deaths that year).

## openlibrary_book_ratings.csv (4.2 Priors and Posteriors)
- Origin: Open Library monthly data dump, ratings file `ol_dump_ratings_2026-11-30.txt.gz` (1,080,014 star ratings on 714,327 works, 2018-06 to 2026-11), https://openlibrary.org/developers/dumps , item https://archive.org/details/ol_dump_2026-11-30 . Titles, authors and first publication year from the Open Library Search API (https://openlibrary.org/search.json), fetched 2026-12-14 for works with 20 or more ratings only.
- Author/institution: Open Library (Internet Archive); ratings are given by Open Library users. License: Open Library states that the Internet Archive "does not assert any new copyright or other proprietary rights" over the data (https://openlibrary.org/developers/licensing); the dumps are published for bulk download, and third-party mirrors label them CC0. Aggregated counts are facts; no user identifiers exist in the dump.
- Processing: ratings counted per work; kept works with 5 or more ratings (19,658 works), sorted by number of ratings.
- Columns: `work_id` (Open Library work key, page at https://openlibrary.org/works/<work_id>); `title`, `author` (first two authors, `; `-separated), `first_publish_year` (blank for works with fewer than 20 ratings or not found, 42 of 2,707); `n_1_star` ... `n_5_star` (number of ratings with that many stars); `n_ratings` (total ratings); `mean_rating_stars` (average rating, 1 to 5 stars).
- Caveats: in our own count of the full dump of 2026-11-30, 56% of all ratings are 4 stars, for reasons we don't know; in this file 30% are 4 stars and 43% are 5 stars. Some heavily rated works have many 1-star and many 5-star ratings with few in between, and the counts alone cannot explain why. The chapter hides the titles of three works for this reason. Pooled mean over the file: 4.011 stars.

## efron_morris_1970_batting.csv (4.2 Priors and Posteriors)
- Origin: B. Efron and C. Morris, "Data Analysis Using Stein's Estimator and its Generalizations", *JASA* 70 (1975) 311-319, Table 1: 18 major-league players after their first 45 at-bats of the 1970 season, and their batting average over the rest of the season. Transcribed via the Stan example-models repository, https://github.com/stan-dev/example-models/blob/master/knitr/pool-binary-trials/efron-morris-75-data.tsv (its season-total columns are dropped: they contain an error for Billy Williams). Spelling corrected to Ron Swoboda.
- Author/institution: Efron and Morris (Stanford / RAND); the numbers are historical baseball statistics (facts, not copyrightable).
- Columns: `player`; `at_bats_first` (45 for everyone); `hits_first` (hits in those 45 at-bats); `avg_first` (hits_first/45); `at_bats_rest` (at-bats in the rest of the 1970 season); `avg_rest` (batting average over the rest of the season, the "truth" used to score estimators).
- Reference results: grand mean of avg_first 0.2654; James-Stein shrinkage factor c = 1 - 15·σ²/Σ(y-ȳ)² = 0.212 with σ² = ȳ(1-ȳ)/45; James-Stein estimate for Clemente 0.294 on the original scale (0.290 on the arcsine scale of the 1975 paper, our computation); total squared error vs avg_rest 0.0857 (raw averages) vs 0.0268 (James-Stein), about 3.2 times smaller.

## Figure _static/bayesian/prior_likelihood_posterior.png (4.2 Priors and Posteriors)
Our own figure, with no data behind it: prior Beta(4, 8), rescaled likelihood of 16 successes in 20 trials, posterior Beta(20, 12). Generated from the repository root with:

```python
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
p = np.linspace(0, 1, 1001)
fig, ax = plt.subplots(figsize=(8, 4))
for (a, b), color, label in [((4, 8), "gray", "prior"), ((17, 5), "darkorange", "data (likelihood)"), ((20, 12), "steelblue", "posterior")]:
    y = stats.beta(a, b).pdf(p)
    ax.plot(p, y, color=color, lw=2.5)
    ax.fill_between(p, y, color=color, alpha=0.2)
    ax.text(p[y.argmax()] + (0.02 if label != "posterior" else 0), y.max() + 0.12, label, color=color,
            ha="right" if label == "posterior" else "left" if label != "prior" else "center", fontsize=13)
ax.set_xlabel("parameter")
ax.set_yticks([])
ax.set_ylim(0, 5.3)
ax.spines[["top", "left", "right"]].set_visible(False)
fig.savefig("_static/bayesian/prior_likelihood_posterior.png", dpi=150, bbox_inches="tight")
```
