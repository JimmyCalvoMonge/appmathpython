# Validation: statistics / correlation_and_regression

## Checker

`.venv/bin/python authoring/tools/check_notebook.py src/statistics/correlation_and_regression.ipynb`: **RESULT: PASS** (execution, skeleton, banned patterns, links (14 checked), jupyter-book build all ok).

Links that refused automated checks:
- https://online.stat.psu.edu/stat501/Lesson03.html: certificate not verifiable by requests, status 200. Legitimate (Penn State STAT 501 lesson on SLR estimation and prediction); expected.

Cross-references to other topics are by name only (Descriptive Statistics, Inferential Statistics, Hypothesis Testing, Analysis of Variance, Gradient Descent, Random Variables, Regression Models in ML, Numerical Linear Algebra); expected.

## Findings

Judged against the author's decision to keep Galton as a short history box and carry regression to the mean with the sensor re-test.

### Math and code review

| Finding | Severity | Status |
|---|---|---|
| "Correlation drops ... to about 0.4" does not match the output | blocking | resolved (cell 16: "about 0.47"; plot prints 0.466) |
| "No library will ask it for us" is false | blocking | resolved (cell 40 reworded; cell 50 prints `ols.t_test("x1 = 1")`, t = 4.925, CI [1.001, 1.003]; cell 51 compares) |
| 2 ppb / 2 % is a design specification; comparison framed loosely | should | resolved (cell 2 box calls it the design specification and adds the 0.5 % / 1 ppbv intercomparison agreement; cell 49 compares with the ceiling, the 0.5 % agreement and the 1.00003 SRP-vs-SRP slope) |
| Spearman drop blamed only on zero-air points | should | resolved (cell 22 adds within-level repeats; exercise 1 asks how much each explains) |
| "Swap between 0.2 and 0.3 ppb ... 300 and 900 ppb" wrong | should | resolved (cell 22: neighbours at 0.2/0.3 vs 998/999 ppb) |
| Justification of (14) imprecise; give exact Fieller limits | should | resolved (cell 53 gives the closed form, (14) as the g -> 0 limit, center shift and 1/(1-g) widening; code output [297.81, 301.45] matches the reviewer's [297.806, 301.450]) |
| `inverse_prediction` wrong when g >= 1 | should | resolved (closed form in code, returns (-inf, inf) when g >= 1, stated in text) |
| Exercise 7 not degraded enough | should | resolved (part (a) states the expected lesson; part (b) simulates noise SD 20/40/60 ppb so g approaches and passes 1) |
| Galton slope SE assumes independent children | should | rejected-ok (Galton data analysis removed per the author's decision; no SE is quoted) |
| Confusing sentence on pooled s | should | resolved (cell 63) |
| "Fieller (exact)" never justified | nit | resolved |
| ML / "most probable line" | nit | resolved |
| Independence implies rho = 0 only with finite variances | nit | resolved |
| r_s = 1 statement with ties | nit | resolved |
| Hypothetical instrument "indistinguishable" | nit | resolved |
| Reference details | nit | partly resolved; theorem and MPV section numbers rejected-ok (unverifiable, reviewer gave conflicting numbers) |
| `inverse_coverage` hard-codes level | nit | resolved (`level=0.95`); refactor rejected-ok |
| Exercise 5 float32 rounding | nit | resolved |

### Voice review

| Finding | Severity | Status |
|---|---|---|
| Galton still a full application section | blocking | resolved (sensor subsection with simulation, two-lines plot, equation (15), r^2 argument; short history box with Plate X; AI tip and exercise 8 rewritten; intro, causation, comment 2 and inverse-regression cross-references updated; seed 2025) |
| Habit of aphoristic closers | blocking | resolved (suggested rewrites/cuts applied in all listed places; two kept, the R^2 line and the extrapolation line) |
| Correlation vs causation lacks a real failure | should | resolved (365-day temperature/ozone/load simulation, r = 0.80 overall, 0.15 within 28-30 deg C, **confounder** defined, invitation to change the slice) |
| Spearman swap sentence wrong | should | resolved |
| "No library will ask it for us" | should | resolved |
| Fieller's g without intuition | should | resolved ("Note: what is this?!" paragraph) |
| Muddled sentence on interval width | should | resolved |
| Code cells back to back | should | resolved (cells 6 and 79 added) |
| Least-squares history box breaks derivation | should | resolved (moved after the comments on (7), three sentences) |
| "Moral" paragraph restates cell 15 | should | resolved (cut) |
| Theorem before its recall bubble | should | resolved (bubble now precedes the theorem, chi-square/t sentence added) |
| Circular simulation check | nit | resolved |
| Bold for emphasis | nit | resolved |
| Bold-label lists | nit | resolved |
| Dangling data credit | nit | resolved |
| Untested claims | nit | resolved (inverse-regression invitation added; extrapolation invitation changed to moving the bend to 700 ppb, a sound change since with the bend at 1000 ppb no curvature is visible inside the range) |

## Numbers and references re-checked

Every number quoted in the text was compared with the stored outputs: r = 0.466 -> "about 0.47"; Spearman 0.9932; confounder r 0.80 / 0.15 / 32 days; NIST digit agreement (13+); s = 0.88, R^2 99.9994 %; CI/PI at 300 ppb 0.317 / 1.826, ratio 5.8; Shapiro p = 0.60, largest residual -2.35 at 999.0; t = 4.93, p 2.1e-5, CIs; paired test 0.625 / 1.14 / 3.29 / 0.002; inverse estimate 299.63 +/- 1.82, g 7.6e-7, coverage 0.953; inverse regression difference < 0.001; averaging table; Levene 0.43 / 1.18 / p = 0.04; extrapolation 2001.0 vs 1900.0, +/- 1.8; sensor re-test 2.92 -> 1.46, r = 0.51, 3 SD -> about 1.5, 1/0.51 about 2.0, product of slopes 0.257 = r^2; leverage 0.107 vs 0.056; typo case -0.001226, 1.00212 -> 1.00089, 0.885 -> 1.651, t 1.11, p 0.27, CI [0.99926, 1.00252]. All consistent. Equation references (1)-(17) all resolve to the right displays; "previous subsection" in cell 71 correctly points to the calibration subsection.

## New problems (all nit, none blocking)

- Cell 34 bubble now sits before the theorem but still says "equation (10) says t comes from a t_{n-2} distribution": a forward reference to the display a few lines below. Readable, since the lead-in sentence announces the theorem.
- Cell 53: after the inserted closed form and g >= 1 paragraph, "Compare it with equation (12)" has a distant antecedent; "it" means approximation (14). Consider "Compare (14) with equation (12)".
- Cell 63: "it matches the photometer's own uncertainty specification" relates the funnel in the customer-vs-NIST residuals to the reference photometer's design specification. The shape argument (absolute at low, relative at high) is fine, but "matches" slightly overstates it given that the specification is a ceiling, not a noise model.
- Cell 24, last paragraph: "where we set x ourselves (as NIST does ...)" followed by "When we set x ourselves the experiment settles the direction" repeats itself a little.
- The 0.5 % intercomparison agreement appears in both the cell 2 box and cell 49; cell 49 points back to the box, so this is acceptable.

## Verdict

**validated**
