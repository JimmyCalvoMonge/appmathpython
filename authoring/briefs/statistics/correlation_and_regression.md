# Brief: Correlation and Regression (1.5, `src/statistics/correlation_and_regression.ipynb`)

All three candidate stories in the map hold up and are kept: the NIST `Norris` ozone-monitor calibration (main thread), Galton's 1886 heights (origin of the word "regression"), and Anscombe's quartet. All numbers below were recomputed from the downloaded files with the project `.venv` (numpy, scipy).

## Story (with sources)

### 1. Main thread: calibrating an ozone monitor against NIST (Norris data)

**What the data are.** NIST's Statistical Reference Datasets (StRD) project includes `Norris`, 36 observations from "a NIST study involving calibration of ozone monitors. The response variable (y) is the customer's measurement of ozone concentration and the predictor variable (x) is NIST's measurement of ozone concentration." The reference listed is "Norris, J., NIST. Calibration of Ozone Monitors." NIST classes it as "Lower Level of Difficulty, Observed Data" (real measurements, not generated numbers).
- Dataset page: https://www.itl.nist.gov/div898/strd/lls/data/Norris.shtml
- Description: https://itl.nist.gov/div898/strd/lls/data/LINKS/i-Norris.shtml
- Data file with certified values: https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Norris.dat

**Who and the system behind it.** James E. Norris worked in NIST's Chemical Science and Technology Laboratory on the ozone **Standard Reference Photometer (SRP)**. Related publication: Norris, J., Klouda, G., Eijgenhuijsen, E., "Ozone Calibration at NIST", NCSL Workshop and Symposium, 1996 (NIST record: https://www.nist.gov/node/701061). I could not get the paper's text. The design report is NISTIR 6963 (Paur, Bass, Norris, Buckley, *Standard Reference Photometer for the Assay of Ozone in Calibration Atmospheres*, February 2003, https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir6963.pdf). Verified facts from NISTIR 6963:
- The SRP measures ozone from 0 to 1000 ppbv (parts per billion by volume) by UV absorption at 254 nm. The main source of uncertainty is the ozone absorption cross-section, which is known to about 1.0 %.
- It was designed for the U.S. EPA's ozone calibration needs, with a standard uncertainty of 2 ppbv from 1 to 100 ppbv and 2 % from 100 to 1000 ppbv.
- 31 SRPs had been built since 1983 (as of 2003). Two are at NIST, and others are at EPA and state laboratories and in about a dozen other countries. An SRP is the top of the traceability chain for ozone measurements used in air-quality regulation.
- How a comparison works (quote): "A typical SRP calibration run is composed of ten ozone concentrations covering the range of 30 ppbv to 1 000 ppbv measured in random order with an additional zero air level measured at the beginning and end of the run ... The twelve ozone concentrations ... are fitted to a line by linear least-squares regression to determine the slope and intercept of the calibration function." NIST reports the slope, the intercept, their standard deviations, Rsq, and the residual standard deviation. This is exactly the content of this notebook.
- For SRP-vs-SRP comparisons the average slope was 1.00003 (relative standard uncertainty about 0.06 %), and the intercept was "on average ... not statistically different from zero".

**Why it matters.** Ozone is a regulated air pollutant. A field monitor that reads 0.2 % high or 2 ppb low changes compliance decisions. Calibration means comparing the instrument against a reference at known levels, fitting a line, and then using that line in reverse: a future reading of the instrument is converted to a best estimate of the true concentration, with an uncertainty. The structure of the Norris data (about 11 levels from 0 to about 1000, with roughly 3 repeats each, plus several zero-air points) matches the NISTIR protocol, but the inference that Norris is one of these runs is mine and is not stated by NIST.

**Units.** NIST's Norris pages do not state units. ppb(v) is a strong inference: the range is 0 to 999, which matches the SRP range 0 to 1000 ppbv, and NISTIR 6963 works in ppbv. The CSV columns are named `_ppb`. The writer should say "in ppb (the unit used by NIST ozone standards)" rather than present the unit as certified.

**Certified values (NIST, quoted to 15 to 16 significant digits; our code reproduces all of them to about 13 digits):**

| Quantity | Certified value |
|---|---|
| B0 (intercept) | -0.262323073774029 |
| SD of B0 | 0.232818234301152 |
| B1 (slope) | 1.00211681802045 |
| SD of B1 | 0.429796848199937E-03 |
| Residual standard deviation | 0.884796396144373 |
| R-squared | 0.999993745883712 |
| Regression SS (df 1) | 4255954.13232369 |
| Residual SS (df 34) | 26.6173985294224 |
| Residual mean square | 0.782864662630069 |
| F statistic | 5436385.54079785 |

Hand-coded least squares in float64 gave b0 = -0.2623230737740414, b1 = 1.0021168180204545, s = 0.884796396144381, R^2 = 0.9999937458837117, which agree with the certified values to 13 or more digits. `scipy.stats.linregress` returns the same values, including `stderr` and `intercept_stderr`.

**What an engineer concludes (computed here, not published by NIST):**
- Pearson r = 0.99999687. Spearman rho = 0.9932. Spearman is *lower* because the 6 near-zero points (0.1 to 0.6 ppb) are ordered differently by the two instruments: noise at the 0.3 ppb level scrambles the ranks there.
- **Is the monitor calibrated? Test slope = 1 and intercept = 0** (this is the NIST e-Handbook test, section 2.3.6.6): t for slope = (1.0021168 - 1)/0.00042980 = **4.93**, and t for intercept = -0.2623/0.2328 = **-1.13**, against t(0.975, 34) = 2.032. The 95 % CI for the slope is [1.00124, 1.00299] and does not contain 1. The CI for the intercept is [-0.735, 0.211] and contains 0. So there is no constant offset, but the customer's monitor reads about **0.21 % high**, an error proportional to concentration. That is about 2 ppb at 1000 ppb: tiny next to R^2 = 0.99999 but statistically clear. This gives the notebook a contrast to draw: an R^2 of 0.99999 does not mean "no correction needed".
- **"If the instrument reads 300, what is the true value?"** Inverse prediction: x-hat = (300 - b0)/b1 = **299.63 ppb**. The approximate 95 % interval for a single new reading is ±1.82 ppb, about [297.81, 301.45]. The Fieller (exact) interval gives the same to 2 decimals, because g = t^2 s^2/(b1^2 Sxx) is about 7.6e-7, negligible.
- **CI vs PI at x0 = 300:** y-hat = 300.373, 95 % CI for the mean response is ±0.317, and 95 % PI for a new reading is ±1.826. The PI is about 6 times wider. At x0 = 2000 (extrapolation, twice the calibrated range) the CI is ±1.41 and the PI ±2.29. These formula intervals look tame, but the real risk lies elsewhere: the photometer's range ends at 1000 ppb, and above it nothing guarantees linearity. That is the answer to "where would an extrapolation fail?" The data cannot reveal it.
- **Residuals:** Shapiro-Wilk p = 0.60 (no evidence against normality). The spread grows with concentration: residual SD is 0.43 ppb for x < 150 (n = 12) and 1.18 ppb for x > 550 (n = 15), with Levene p = 0.04. This matches the SRP's own uncertainty specification (absolute at low levels, relative at high levels). It is a mild violation of constant variance and a good residual-plot exercise, because weighted least squares is the fix but is out of scope. The largest residual is -2.35 at x = 999.0.
- The mean of (y - x) is 0.625 ppb with SD 1.14. The paired difference view (from 1.3) gives a different, weaker answer than the regression, because the bias is proportional to concentration, not constant.

### 2. Galton 1886 and the word "regression"

Source: Francis Galton, "Regression Towards Mediocrity in Hereditary Stature", *Journal of the Anthropological Institute of Great Britain and Ireland*, 15 (1886), 246-263, Plates IX and X. I read a scanned copy (Zenodo record 1449548, https://zenodo.org/record/1449548/files/article.pdf, a JSTOR-derived scan). Verified from the text:
- Galton first studied the effect with **sweet-pea seeds** (lecture at the Royal Institution, 9 February 1877, "Typical Laws of Heredity"). He found that "the mean filial regression towards mediocrity was directly proportional to the parental deviation from it", but he did not trust the exact ratio. In 1877 he called it "reversion". He later used "regression". (Sources: the 1886 paper; MacTutor, https://mathshistory.st-andrews.ac.uk/Biographies/Galton.html; galton.org reprint of the 1877 lecture.)
- To get human data he offered **prizes for Family Records**, "lest a bias should be given to the returns" (he did not say what the data were for).
- "My data consisted of the heights of 930 adult children and of their respective parentages, 205 in number." Female heights were "transmuted" to male equivalents by multiplying by **1.08**. The table itself counts **928** children. Both numbers appear in the paper.
- The "level of mediocrity" (population mean) was **68¼ inches** (without shoes).
- The law: "the height-deviate of the offspring is, on the average, **two-thirds** of the height-deviate of its mid-parentage." The mid-parent is the average of the father's height and 1.08 times the mother's height.
- The converse, which is the best teaching point: "Because the most probable deviate of the son is only two-thirds that of his mid-parentage, it does not in the least follow that the most probable deviate of the mid-parentage is 3/2 ... that of the son." The two regression lines differ.
- Plate X ("Diagram based on Table I") shows that the smoothed contours of equal frequency are **concentric ellipses**. Galton read off the regression line as the locus of the points where each ellipse has a vertical or horizontal tangent. This is the geometric origin of correlation and the bivariate normal.
- He found the effect presented in his 1885 Presidential Address to the Anthropological Section of the British Association (Aberdeen). The 1886 paper gives the data behind it.

Recomputed from the 928-row table (file `galton_1886_heights.csv`):
- child on mid-parent: slope **0.646** (SE 0.041), intercept 23.94. This is Galton's "two-thirds".
- mid-parent on child: slope **0.326**, about one-third, which confirms Galton's "converse" remark numerically.
- r = **0.459**. Spearman = 0.425. Check: slope = r * s_child/s_midparent = 0.459 * 2.518/1.787 = 0.646.
- Means: mid-parent 68.31 in, child 68.09 in. SDs: mid-parent 1.79 in, child 2.52 in. The mid-parent SD is about child SD/sqrt(2), because it is an average of two heights.
- Verification against the paper: Galton's text example "18 of the height of 69.2 inches ... born to mid-parents of the height of 70.5" and "25 children of 70.2 inches born to mid-parents of 69.5" both match the cross-tab of our file exactly.

Historical follow-up (for a short note): Galton, "Co-relations and their measurement, chiefly from anthropometric data", *Proc. Royal Society* 45 (1888), 135-145, coined "co-relation". Karl Pearson gave the product-moment formula in "Mathematical Contributions to the Theory of Evolution. III. Regression, Heredity, and Panmixia", *Phil. Trans. R. Soc. A* 187 (1896), 253-318. Charles Spearman introduced rank correlation in "The proof and measurement of association between two things", *American Journal of Psychology* 15 (1904), 72-101. I checked these citations with a search but did not reopen the papers.

**Caution for the writer:** Galton was the founder of eugenics, and the 1886 paper's closing paragraphs draw social conclusions from it. Hanley's notebook and the "Regression toward the mean" Wikipedia article both mention this. One honest sentence is enough. Do not hide it, and do not make it the topic.

### 3. Anscombe's quartet

F. J. Anscombe, "Graphs in Statistical Analysis", *The American Statistician* 27(1), February 1973, 17-21 (JSTOR 2682899; the DOI is given as 10.1080/00031305.1973.10478966 or 10.2307/2682899 in different places, so cite by JSTOR). Anscombe constructed four x-y sets of 11 points to argue that textbooks and statistical programs paid too little attention to graphs. Recomputed:

| Set | mean x | var x | mean y | var y | r | fitted line |
|---|---|---|---|---|---|---|
| I | 9.0 | 11.0 | 7.501 | 4.127 | 0.8164 | y = 3.0001 + 0.5001 x |
| II | 9.0 | 11.0 | 7.501 | 4.128 | 0.8162 | y = 3.0009 + 0.5000 x |
| III | 9.0 | 11.0 | 7.500 | 4.123 | 0.8163 | y = 3.0025 + 0.4997 x |
| IV | 9.0 | 11.0 | 7.501 | 4.123 | 0.8165 | y = 3.0017 + 0.4999 x |

The usual rounded summary is mean x = 9, var x = 11, mean y = 7.50, var y = 4.12 to 4.13, r = 0.816, line y = 3.00 + 0.500 x. The four sets are I, roughly linear with noise; II, a smooth curve (quadratic); III, perfectly linear except one outlier; IV, all x = 8 except one point at x = 19 that alone determines the slope (a high-leverage point). A modern follow-up worth one sentence: Matejka and Fitzmaurice's "Datasaurus Dozen" (CHI 2017). I did not verify this citation.

### Historical note on the method: least squares

Adrien-Marie Legendre published the first clear account of the method of least squares in 1805, as an appendix to his work on comet orbits. Gauss published it in 1809 (*Theoria motus*) and claimed he had used it since 1795, which started a priority dispute. Gauss's 1801 prediction of the orbit of Ceres, which Giuseppe Piazzi had discovered on 1 January 1801 and then lost in the Sun's glare, let Franz Xaver von Zach recover the asteroid. Robert Adrain published the idea independently in 1808. Source: https://en.wikipedia.org/wiki/Least_squares (History section). Least squares was born from astronomers fitting curves to noisy measurements, and NIST still certifies software on exactly this computation 200 years later.

## Data

All three files are in `/Users/jimmy_calvo/Desktop/applied_math_python/src/statistics/data/`. They are CSV, small (all under 10 KB), and were never executed, only parsed.

| File | Rows | Columns |
|---|---|---|
| `nist_norris.csv` | 36 | `obs`, `customer_reading_ppb`, `nist_reference_ppb` |
| `galton_1886_heights.csv` | 928 | `midparent_height_in`, `child_height_in` |
| `anscombe_quartet.csv` | 44 | `dataset` (I-IV), `x`, `y` |

Regression convention for Norris: **x = `nist_reference_ppb` (predictor), y = `customer_reading_ppb` (response)**. This matches the NIST certified model y = B0 + B1 x. Do not swap them, or the certified values will not match.

### DATA_SOURCES entry

```markdown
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

## galton_1886_heights.csv

- **Origin:** Table I of F. Galton, "Regression Towards Mediocrity in Hereditary Stature", Journal of the Anthropological Institute of Great Britain and Ireland 15 (1886), 246-263. Expanded to one row per child from the cross-tabulation as distributed in the R package HistData (`Galton`), via Rdatasets: https://vincentarelbundock.github.io/Rdatasets/csv/HistData/Galton.csv
- **Author / institution:** Francis Galton (1822-1911). Digitized by Michael Friendly (HistData).
- **License:** Public domain (published 1886; the author died in 1911). The R package wrapper is GPL, but the table values are Galton's published data.
- **Rows:** 928 adult children of 205 mid-parents.
- **Columns:**
  - `midparent_height_in`: mid-parent height in inches, (father + 1.08 x mother)/2, at the center of Galton's 1-inch class. 64.0 stands for "below 64.5" and 73.0 for "above 72.5".
  - `child_height_in`: adult child's height in inches at the center of Galton's class. Daughters' heights were multiplied by 1.08 before tabulation. 61.7 stands for "below 62.2" and 73.7 for "above 73.2".

## anscombe_quartet.csv

- **Origin:** F. J. Anscombe, "Graphs in Statistical Analysis", The American Statistician 27(1) (1973), 17-21. Values as distributed in R's `datasets::anscombe`, via Rdatasets: https://vincentarelbundock.github.io/Rdatasets/csv/datasets/anscombe.csv, reshaped to long format.
- **Author / institution:** Francis J. Anscombe (Yale University).
- **License:** The 44 numbers are factual values from a published table, distributed with base R (R Core Team). They are treated as public-domain facts.
- **Rows:** 44 (4 datasets x 11 points).
- **Columns:**
  - `dataset`: I, II, III, or IV
  - `x`, `y`: the coordinates (dimensionless, constructed data)
```

## Images

All files are in `/Users/jimmy_calvo/Desktop/applied_math_python/_static/statistics/`.

| File | Source | Author | License | Suggested caption |
|---|---|---|---|---|
| `galton_1886_correlation_diagram.jpg` (745x631) | https://commons.wikimedia.org/wiki/File:Galton%27s_correlation_diagram_1875.jpg | Francis Galton, 1886 | Public domain | *Galton's "Diagram based on Table I" (Plate X of "Regression Towards Mediocrity in Hereditary Stature", 1886): mid-parent height against adult child height, with the ellipse of equal frequency and the two regression lines. Francis Galton, public domain, via Wikimedia Commons.* |
| `galton_portrait_wellcome.jpg` (resized to 580x900) | https://commons.wikimedia.org/wiki/File:Portrait_of_Francis_Galton_Wellcome_L0000543.jpg | Wellcome Collection (from Galton's *Memories of My Life*, 1908) | CC BY 4.0 | *Francis Galton (1822-1911). Wellcome Collection, CC BY 4.0, via Wikimedia Commons. Image resized.* |
| `ozone_monitoring_station_cove_mountain.jpg` (resized to 750x1000) | https://commons.wikimedia.org/wiki/File:Cove-mtn-air-quality-station-tn1.jpg | Brian Stansberry, 2009 | CC BY 3.0 | *An air-quality monitoring station on Cove Mountain, Great Smoky Mountains National Park, which measures ozone among other pollutants. Monitors like these are calibrated against reference standards. Photo: Brian Stansberry, CC BY 3.0, via Wikimedia Commons. Image resized.* |

The Commons file name of the diagram says "1875", but it is wrong. The image is Plate X of the 1886 paper: the 1886 text refers to "Plate X" for the ellipses, and the figure header reads "Diagram based on Table I (all female heights are multiplied by 1.08)". Use 1886 in the caption. I found no freely licensed photo of the NIST Standard Reference Photometer. NISTIR 6963 has figures, but they come from a scanned report and their reuse status is unclear, so I skipped them.

## Useful links

All were opened and returned HTTP 200 on 2026-11-27.

1. NIST StRD, Norris dataset page (data and certified values): https://www.itl.nist.gov/div898/strd/lls/data/Norris.shtml
2. NIST/SEMATECH e-Handbook, 2.3.6.6 "Calibration of future measurements": the inverse formula X' = (Y' - a)/b and the slope = 1, intercept = 0 tests used above. https://www.itl.nist.gov/div898/handbook/mpc/section3/mpc366.htm. The sibling page 2.3.6.7 "Uncertainties of calibrated values" is at https://www.itl.nist.gov/div898/handbook/mpc/section3/mpc367.htm
3. Penn State STAT 501, Lesson 3 "SLR Estimation & Prediction" (confidence vs prediction intervals; CC BY-NC 4.0): https://online.stat.psu.edu/stat501/Lesson03.html. The old URL scheme `/stat501/lesson/3/...` now returns 404.
4. StatQuest with Josh Starmer, "Linear Regression, Clearly Explained!!!" (YouTube): https://www.youtube.com/watch?v=7ArmBVF2dCs
5. James Hanley's Galton page (McGill): photos of Galton's notebook, the family-level data, and context for the 1.08 "transmutation": https://jhanley.biostat.mcgill.ca/galton/
6. SciPy `scipy.stats.linregress` documentation (returns `slope`, `intercept`, `rvalue`, `pvalue`, `stderr`, `intercept_stderr`): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.linregress.html

## AI tip ideas

1. **Derive the least-squares formulas and check against NIST.** Prompt: "Derive the least-squares estimates of the intercept and slope for y = b0 + b1 x by minimizing the sum of squared residuals, and give the standard error of each." Look for b1 = Sxy/Sxx, b0 = ybar - b1 xbar, SE(b1) = s/sqrt(Sxx), and SE(b0) = s sqrt(1/n + xbar^2/Sxx) with s^2 = SSE/(n-2). Check: code the formulas, run them on `nist_norris.csv`, and compare to the certified values to 10 or more digits. A sign error or an n instead of n-2 shows up immediately: with n, s would be 0.8599 instead of 0.8848.
2. **Inverse prediction ("the instrument reads 300").** Prompt: "My calibration line is y = b0 + b1 x. A new instrument reading is y0. How do I estimate the true x and give a 95 % interval?" Look for x-hat = (y0 - b0)/b1, the approximate SE s/|b1| * sqrt(1 + 1/n + (x-hat - xbar)^2/Sxx), and a mention of Fieller's method or the g term. Check by simulation: draw new readings at a known x = 300 from the fitted model (normal noise with SD s), invert each one, and confirm that about 95 % of the intervals cover 300. Also compare the assistant's answer to the notebook's ±1.82 ppb.
3. **Why do the two regression lines differ? (Galton's converse.)** Prompt: "Why is the regression slope of child height on mid-parent height not the reciprocal of the slope of mid-parent height on child height?" Look for: both slopes equal r times a ratio of SDs, their product is r^2, and the lines coincide only if |r| = 1. Check: compute both slopes on `galton_1886_heights.csv` (0.646 and 0.326) and verify that their product equals r^2 = 0.2105.

A fourth, lighter option: ask for "four datasets with the same mean, variance, correlation and regression line", then check the assistant's numbers with `groupby('dataset')` on the quartet. Assistants often misremember Anscombe's values.

## Notes for the writer

- **Variable roles in calibration.** NIST regresses the customer reading (y) on the NIST reference (x). For "what is the true value given a reading", the notebook must *invert* the fit, not regress x on y. Classical calibration inverts the line, as the NIST e-Handbook does. Regressing x on y is "inverse regression" and gives a slightly different estimator. That is a good link to Galton's two lines, but keep it as a remark. Here r is so close to 1 that the two answers differ by less than 0.001 ppb at 300.
- **R^2 = 0.99999 hides a real bias.** The slope test (t = 4.93) shows a statistically significant 0.21 % proportional error, while the intercept is consistent with 0. This is the best single teaching moment in the data. Whether 0.2 % matters is an engineering question: it is about 2 ppb at 1000 ppb, which is the same size as the SRP's own 2 % uncertainty specification, so it is practically negligible.
- **Heteroscedasticity.** The residual spread roughly triples from low to high concentrations. Show it in the residual plot and connect it to the instrument's "2 ppb or 2 %" spec. Do not teach weighted least squares here (out of scope). A one-line pointer is enough.
- **Extrapolation.** The SRP is specified for 0-1000 ppb. Predicting at 2000 ppb produces a neat-looking interval (±2.3 ppb), but nothing in the data supports linearity there. The interval formula assumes the model is true.
- **Spearman below Pearson** (0.993 vs 0.99999) on Norris is surprising at first. It comes from rank scrambling among the near-zero points. This makes a good conceptual exercise: Spearman uses only order, so noise at 0.3 ppb counts as much as noise at 1000 ppb.
- **Galton table coding.** The values are class centers, and the open-ended classes are coded at the extremes (see the column notes). There are many tied points, so use jitter or point size when plotting. The fitted slope is 0.646 rather than exactly 2/3 because of the grouping and coding. Hanley (2004, *The American Statistician* 58:237-243, "'Transmuting' Women into Men") reanalyzed the raw notebook and questioned the 1.08 factor. The richer family-level transcription (`GaltonFamilies`, 934 children, with sex) exists, but Hanley's site gives no license for it, so I did not download it.
- **Galton's numbers in the paper.** The text says 930 children, but Table I sums to 928. Quote 928 when talking about the data.
- **Anscombe IV** has x = 8 for 10 of the 11 points. A naive Spearman correlation or anything that divides by the variance of x within the cluster is degenerate there. It is a natural place for a leverage remark.
- **Boundary reminders.** One-way ANOVA as regression on indicators was forward-referenced from 1.4. A short remark here closes the loop, but multiple regression belongs to Regression Models (ML). The Galton board belongs to 2.5, so do not use the quincunx image here.
- **Unverified items:** the units of the Norris data (ppb is inferred), the claim that the Norris data are one SRP comparison run, the text of Norris et al. (1996), the exact year Galton switched from "reversion" to "regression" (1877 vs 1885-86 is documented, but the precise date of the change is not), and the Datasaurus citation.
- **Questions an engineer would ask of this data.** Does the monitor need a correction, and is that correction a constant offset or a scale factor? How large is the uncertainty of one corrected reading compared with the instrument spec? Would repeated readings (averaging k of them) shrink the prediction interval, and by how much (the "1" in the PI becomes 1/k)? What happens between calibration levels, and above the top level? If one calibration point were mis-recorded (try changing 998.5 to 989.5), how much would the slope move, and would the residual plot catch it?
