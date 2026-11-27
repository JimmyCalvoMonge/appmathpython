# Math and code review: Correlation and Regression

Scope of checks: re-derived the covariance/correlation bounds, the Spearman shortcut, the normal equations and Hessian, the SST = SSR + SSE decomposition, the mean/variance of both estimators, the CI/PI variances, the Fieller quadratic (coefficients in `inverse_prediction` are correct: with $u = x_0 - \bar x$ and $a = y_0 - \bar y$, $y_0 - \hat\theta_0 - \hat\theta_1 x_0 = a - \hat\theta_1 u$), equation (17) for both slope and intercept, the hat-value bounds and the ellipse/regression-line tangency claim. Re-executed the notebook in a fresh kernel outside the repo: every output reproduces exactly with seed 1886, no warnings. Independent recomputation (plain numpy, no notebook code): all ten NIST certified values to 13+ digits; Fieller closed form at $y_0 = 300$ gives [297.806, 301.450], approximate (14) gives 299.628 ± 1.822, $g = 7.597\times 10^{-7}$; typo case: slope change −0.0012256 computed vs −0.0012256 from (17) (agreement to 13 digits, as it must since $\hat\theta_1$ is linear in $y$), intercept change +0.26375 both ways, typo residual −7.69 vs next largest 2.61, $t$ = 1.11. Every other number quoted in the text matches the outputs except one (first finding). NISTIR 6963 (PDF text layer) confirms: 31 SRPs since 1983, two at NIST, ten at EPA/state labs, twelve other countries, the run description quote, average SRP-vs-SRP slope 1.00003 (0.06 %), and the 2 ppbv / 2 % figures, which are *design specifications* (see below). The e-Handbook 2.3.6.6 does test $a = 0$, $b = 1$ with $t$ and gives $X' = (Y' - \hat a)/\hat b$. Casella and Berger, 2nd ed., Section 11.3 is the right place for the theorem (11.3.4 for the normal-errors distribution theory, 11.3.5 for intervals at $x_0$).

On the specific questions raised: (a) the Fieller interval and its coverage simulation are correct; (b) "Equation (17) predicts the change exactly" is true; (c) "roughly ten times smaller" is arithmetically right (0.21 % vs 2 % above 100 ppb; 0.2 ppb vs 2 ppb at 100 ppb; even smaller below), and the brief's "same size" was the error. The comparison is still framed in a misleading way (finding below).

### "Correlation drops ... to about 0.4" does not match the output
- severity: blocking
- location: cell 15, first paragraph
- problem: "ten perfectly aligned points whose correlation drops from 1 to about 0.4 because of a single bad value". The figure title in cell 14 prints r = 0.466 (I get 0.4663).
- fix: "drops from 1 to about 0.47".

### "No library will ask it for us" is false
- severity: blocking
- location: cell 37, end of first paragraph
- problem: "The question we care about is $H_0: \theta_1 = 1$, and no library will ask it for us." statsmodels does it in one line: `ols.t_test("x1 = 1")` returns t = 4.925 and the CI [1.001, 1.003]. The defaults just test 0.
- fix: "... and the default output does not ask it. We do it by hand in the applications below (in `statsmodels`, `ols.t_test("x1 = 1")` gives the same answer)." Optionally print it in cell 45 as a cross-check.

### The 2 ppb / 2 % figures are a design specification, and the comparison with the monitor's bias is framed loosely
- severity: should
- location: cell 2 (Real world box) and cell 46, paragraph "Does the error matter in practice?"
- problem: NISTIR 6963 says "the design specifications called for an instrument with a standard uncertainty of 2 ppbv in the range of 1 ppbv to 100 ppbv and 2% in the range of 100ppbv to 1000 ppbv ... each SRP has met or exceeded the design specifications". The box reads as if 2 ppb / 2 % were the SRP's achieved uncertainty. The real performance is much better: the cross-section's relative standard uncertainty is 0.58 % in the report's budget, and the network intercomparisons agree "to better than 0.5% over the concentration range 100 ppbv to 1000 ppbv and ± 1 ppbv over 0 ppbv to 100 ppbv". Cell 46 then sets the customer monitor's bias against the *reference* instrument's loose design ceiling, which makes the bias look ten times less important than it is. The "ten times" arithmetic itself is correct.
- fix: Box: "... the design specification, set by EPA's calibration needs, called for a standard uncertainty of 2 ppbv from 1 to 100 ppbv and 2 % from 100 to 1000 ppbv, and every SRP built met or exceeded it." Cell 46: "The design specification of the photometer itself is 2 ppb up to 100 ppb and 2 % above, so the bias is roughly ten times smaller than that ceiling. It is also below the 0.5 % to which reference photometers agree with each other in NIST's annual intercomparisons, but it is clearly larger than the 1.00003 ± 0.06 % slope of a photometer-vs-photometer comparison."

### Spearman explanation blames only the zero-air points; the within-level repeats matter too
- severity: should
- location: cell 21; exercise 1 (cell 79)
- problem: The text explains the whole drop of Spearman (0.9932) by the six zero-air points. Without them Spearman is 0.9973, still clearly below Pearson (0.999996). The remaining gap comes from the roughly three repeats at each level, whose readings, a few ppb apart, are also ordered differently by the two instruments. The zero-air points account for only about 60 % of $1 - r_s$. Exercise 1 will show the reader that the explanation is incomplete.
- fix: Add: "The zero-air points are not the only culprits: at each calibration level the three repeats sit within a few ppb of each other, and the two instruments order them differently too (exercise 1)." Keep exercise 1 as is. It becomes a good check of this sentence.

### "A swap between 0.2 and 0.3 ppb counts as much as a swap between 300 and 900 ppb" is wrong as stated
- severity: should
- location: cell 21
- problem: Swapping the ranks of a 300 ppb and a 900 ppb point changes the ranks by about 18 places and costs a huge $d_i^2$. A swap of two neighbouring values, as at 0.2 and 0.3 ppb, costs $d_i^2 = 1$. The intended point is that a swap of *neighbours* costs the same whatever the size of the disagreement behind it.
- fix: "Spearman counts a swap of two neighbouring values caused by a 0.3 ppb disagreement exactly as much as a swap of two neighbours caused by a 30 ppb disagreement."

### The justification of approximation (14) is imprecise; give the exact Fieller limits
- severity: should
- location: cell 48, "is small, the quadratic term $(x_0 - \bar{x})^2/S_{xx}$ barely matters"
- problem: The term $(x_0-\bar x)^2/S_{xx}$ does matter: it is still inside (14), and it dominates far from $\bar x$. What becomes negligible when $g$ is small is the curvature term $t^2 s^2 u^2/S_{xx}$ relative to $\hat\theta_1^2 u^2$ in the quadratic. Solving it gives
  $x_0 \in \bar x + \dfrac{(\hat x_0 - \bar x) \pm \frac{t s}{|\hat\theta_1|}\sqrt{(1-g)\left(1 + \frac1n\right) + \frac{(\hat x_0 - \bar x)^2}{S_{xx}}}}{1 - g}$,
  which reduces to (14) when $g = 0$. I checked that this closed form matches the `np.roots` output: [297.806, 301.450].
- fix: Replace the sentence with "Solving the quadratic gives [closed form above]. When $g$ is small, $1 - g \approx 1$ and we get the approximate interval (14)." This also shows the reader *how* the two intervals separate: the center moves away from $\bar x$ and the interval widens by $1/(1-g)$.

### `inverse_prediction` silently returns a wrong interval when g ≥ 1
- severity: should
- location: cell 49, `u_low, u_high = np.sort(np.roots(coeffs).real)`
- problem: When the leading coefficient $\hat\theta_1^2(1-g)$ is $\le 0$, the Fieller set is unbounded (the whole line, or the outside of two roots). With complex roots the code takes `.real` and returns a zero-width "interval". Example: `x = [1, 2, 3, 4]`, slope 0.1, noise SD 1 gives $g = 18.5$ and "Fieller" = [2.478, 2.478]. With real roots it returns the bounded *complement* of the true set. Exercise 7 invites readers to push the function towards poor calibrations, so they can hit this.
- fix: Before the roots: `if g >= 1: return x0_hat, half, (-np.inf, np.inf), g  # slope not distinguishable from 0: unbounded set`. Or use the closed form above, which also makes `np.roots` and the `.real` unnecessary. Add one line to the text saying the function reports an unbounded set in that case.

### Exercise 7's "degraded calibration" is not degraded enough to show anything
- severity: should
- location: cell 79, exercise 7
- problem: Keeping the points between 200 and 400 ppb leaves 6 points at two levels (≈228 and ≈338). Then $g = 3.0\times 10^{-4}$, and at $y_0 = 300$ the approximate and Fieller intervals are [296.66, 301.74] and [296.67, 301.75]. At $y_0 = 900$ they are [885.88, 907.72] and [886.06, 907.90]. The exercise implies that something visible happens ("How do they compare now? What happens to Fieller's interval for a reading of 900?"). Only a 0.2 ppb shift appears, and Fieller stays a bounded interval.
- fix: Either keep the exercise but state the expected lesson ("even with 6 points $g$ stays tiny; the extrapolation to 900 is what widens both intervals"), or degrade further. For example, keep only the three points near 338 ppb plus a few near 228 and add noise of SD 20 ppb with `rng` until $g$ approaches 1, then ask what happens as $g \to 1$. If the second route is chosen, the previous finding must be fixed first.

### Galton slope SE assumes independent children, but siblings share parents
- severity: should
- location: cell 63 (printed SE) and cell 65, "$0.646 \pm 0.041$"
- problem: The 928 children come from 205 families, and every child of a family has the same mid-parent value. Their deviations from the line are correlated (shared family environment and genes beyond the mid-parent), which violates assumption 3, so the linregress SE of 0.041 is optimistic. The heights are also class centres, not measurements. Also, "±" here means one SE, while everywhere else in the notebook "±" is a 95 % half-width.
- fix: "The slope is 0.646 (standard error 0.041, computed as if the 928 children were independent, which siblings are not, so the real uncertainty is somewhat larger): Galton's 'two-thirds'."

### Confusing sentence about which readings the pooled s misstates
- severity: should
- location: cell 58, second paragraph
- problem: "So the prediction interval at 300 ppb is a bit too wide for low readings and too narrow near 1000 ppb." A prediction interval "at 300 ppb" cannot be too wide "for low readings". Also, the standard errors of the slope and intercept (not only the PIs) are affected.
- fix: "So the prediction intervals are a bit too wide for low readings and too narrow near 1000 ppb, and the standard errors (9) are only approximately right."

### "Fieller (exact)" is never justified
- severity: nit
- location: cells 48 and 50
- problem: The reader is told Fieller is exact but not why. The reason is one line, and it is the same argument the notebook already used: $(Y_0 - \hat\theta_0 - \hat\theta_1 x_0)/\bigl(s\sqrt{1 + 1/n + (x_0-\bar x)^2/S_{xx}}\bigr) \sim t_{n-2}$ exactly under assumptions 1 to 5, so the set of $x_0$ where it is at most $t_{0.975}$ in absolute value covers the true $x_0$ with probability exactly 95 %.
- fix: Add that sentence after "known as Fieller's interval". The simulation of cell 51 then reads naturally as a check of the *approximate* interval, which is what it tests.

### Maximum likelihood needs i.i.d. normal errors with equal variance, and it is not the "most probable" line
- severity: nit
- location: cell 22, "Why squares?"
- problem: "when the errors are normal, minimizing equation (5) is the same as maximizing the likelihood of the data, so least squares is the 'most probable' line". This needs independent errors with a common variance. "Most probable line" is a Bayesian phrase: ML maximizes the probability of the data, not of the line.
- fix: "when the errors are independent and normal with a common variance, minimizing equation (5) is the same as maximizing the likelihood, so least squares is the line under which the observed data are most probable."

### Independence implies ρ = 0 only with finite variances
- severity: nit
- location: cell 13, Learning bubble
- problem: "Independent variables have $\rho = 0$". $\rho$ is undefined without finite, positive variances.
- fix: "Independent variables with finite variances have $\rho = 0$ ..."

### r_s = 1 statement with ties
- severity: nit
- location: cell 15, last paragraph
- problem: "$r_s = 1$ exactly when the order of the $y$ values matches the order of the $x$ values". With ties in only one variable, the orders can agree weakly while $r_s < 1$.
- fix: "... when the ranks of the $y$ values equal the ranks of the $x$ values (with no ties, when the orders match)".

### Hypothetical instrument "indistinguishable from the real one" overstates
- severity: nit
- location: cell 62
- problem: The hypothetical instrument has slope 1 and constant noise, so it differs from the Norris monitor (slope 1.0021, funnel). The point is that it is indistinguishable from a straight line inside the range.
- fix: "Inside the calibrated range this hypothetical instrument is exactly linear: the residuals, $R^2$ and the tests would all look perfect."

### Reference details for the distribution theory
- severity: nit
- location: cell 31 (after the Theorem) and cell 80, Theory references
- problem: Casella and Berger Section 11.3 is correct. Pointing to Theorem 11.3.3 (sampling distributions under the conditional normal model) would make it easy to find. The Montgomery–Peck–Vining entry has no edition or year. Their Chapter 2 states the $\chi^2_{n-2}$ and independence results but defers the proofs to an appendix. The calibration/inverse-estimation problem (Fieller-type interval) is treated in a later chapter of that book, and that is the natural reference for cells 48 to 51. I could not open the book to give exact section numbers.
- fix: "Casella and Berger, Section 11.3 (Theorem 11.3.3)". Give an MPV edition and year (e.g. 5th ed., Wiley, 2012), and cite its inverse-estimation/calibration section next to the e-Handbook for Fieller's interval after checking the section number.

### `inverse_coverage` hard-codes the level and repeats the fitting code
- severity: nit
- location: cell 51
- problem: `t = stats.t.ppf(0.975, n - 2)` is fixed while `inverse_prediction` takes `level`. The first six lines repeat `simulate_calibrations`.
- fix: Either accept `level=0.95` like its sibling, or say in the docstring comment "95 %". Optionally factor the batch refit out of `simulate_calibrations` and reuse it.

### Exercise 5: float32 also rounds the shifted data
- severity: nit
- location: cell 79, exercise 5
- problem: After adding $10^6$, float32 has a resolution of 0.0625 near $10^6$, so the inputs themselves are rounded. The two-pass formula then gives 1.0021166, about 6 digits rather than 13, and the shortcut gives 0.506. Readers may think the two-pass formula is also "failing".
- fix: Add: "(the two-pass formula will not match all digits either, because float32 cannot even store $10^6 + 0.2$ exactly; compare how many digits each one keeps)".

## Writer response

1. "Correlation drops ... to about 0.4" (blocking): fixed. The text now says "about 0.47".
2. "No library will ask it for us" (blocking): fixed. The text now says the default output does not ask it. A new cell after the paired-test setup prints `ols.t_test("x1 = 1")` (t = 4.925, CI [1.001, 1.003]), followed by one sentence comparing it with our hand result.
3. 2 ppb / 2 % is a design specification (should): fixed. The SRP box calls it the design specification (every SRP met or exceeded it) and adds the better-than-0.5 % / ±1 ppbv intercomparison agreement. The practical-significance paragraph now compares the bias with the design ceiling (ten times smaller), the 0.5 % intercomparison agreement, and the 1.00003 (0.06 %) SRP-vs-SRP slope.
4. Spearman drop is not only the zero-air points (should): fixed. Added the sentence on within-level repeats, pointing to exercise 1, which now asks how much of the gap the zero-air points explain.
5. "Swap between 300 and 900 ppb" (should): fixed. It now compares neighbours at 0.2/0.3 ppb with neighbours at 998/999 ppb.
6. Justification of (14) and exact Fieller limits (should): fixed. The closed form is given in the text, (14) is derived as its $g \to 0$ limit, and the text explains the center shift and the $1/(1-g)$ widening.
7. `inverse_prediction` with g ≥ 1 (should): fixed. The function now uses the closed form (no `np.roots`/`.real`), returns `(-inf, inf)` when g ≥ 1, and the text says so.
8. Exercise 7 not degraded enough (should): fixed. Part (a) keeps the 200–400 ppb subset and states the expected lesson (g stays small; the reading of 900 is wide because of extrapolation). Part (b) simulates readings at the same six levels with noise SD 20/40/60 ppb, so that g approaches and passes 1.
9. Galton slope SE assumes independent children (should): no longer applies. Following the author's decision, the Galton data analysis was removed and Galton is now a history box only, so no SE is quoted.
10. Confusing sentence on pooled s (should): fixed. It now says the PIs are too wide at low and too narrow at high concentrations, and that the standard errors (9) are only approximately right.
11. Fieller "exact" not justified (nit): fixed. Added the one-line $t_{n-2}$ pivot argument, and the coverage simulation is now introduced as a check of the *approximate* interval.
12. ML / "most probable line" (nit): fixed with the suggested wording.
13. ρ = 0 needs finite variances (nit): fixed.
14. r_s = 1 with ties (nit): fixed with the suggested wording.
15. Hypothetical instrument "indistinguishable" (nit): fixed. It now says the instrument is exactly linear inside the range.
16. Reference details (nit): partly fixed. I added the MPV edition (5th ed., Wiley, 2012) and noted that the proofs are in the chapter appendix. I did not add a Casella–Berger theorem number: this review gives both 11.3.3 and 11.3.4, and I could not open the book to check. I also left out an MPV calibration section number, which is likewise unverified; the e-Handbook remains the Fieller/calibration reference.
17. `inverse_coverage` hard-codes the level (nit): fixed. It now takes `level=0.95`. Rejected the refactor into a shared batch-refit helper: each simulation stays readable on its own, at the cost of six repeated lines.
18. Exercise 5 float32 rounding (nit): fixed. Added the suggested parenthetical.
