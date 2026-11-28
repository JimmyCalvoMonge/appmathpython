# Math and code review: hypothesis_testing.ipynb

Independent checks (scratch script outside the repo): exact Clopper–Pearson VE interval 89.9994%–97.896% (prints 90.0–97.9, matches paper Table 3); exact scan of n gives 154 cases (k <= 51, power 0.908), 153 -> 0.887, 164 -> k <= 54, power 0.905; equation (4) gives 149.95; exact dynamic-programming computation of the sequential design (no simulation) gives type I 0.02097 / power 0.8656 with futility and 0.02180 / 0.8843 without, naive peeking 0.05646; log10 of the 6-df tail = -28,630.49 via mpmath regularized gamma (scipy `chi2.logsf` returns -inf, so the claim that it underflows is correct); chi2.sf(41.6056, 84) = 0.999971; sign test 2*2^-25 = 5.96e-8; tea test with 12 cups: P(K >= 5) = 0.040. All printed outputs agree with the text, apart from the entries below. Derivations (conditional binomial, equation (2) and its inverse, the composite-null boundary argument, equation (4), the 2-category X^2 = Z^2 identity, p-value uniformity, the union bound, equation (9)) are correct.

Links: the four that return 403 to scripts look legitimate: doi.org/10.1056/NEJMoa2034577 is the correct DOI for Polack et al. 2020, doi.org/10.1080/00031305.2016.1154108 is the correct DOI for Wasserstein & Lazar 2016, and wonder.cdc.gov/natality-expanded-current.html and www.cdc.gov/nchs/fastats/delivery.htm are the real CDC pages (both sites block bots).

### Two-sample sample-size inflation factor is wrong
- severity: blocking
- location: cell 98, "Sensitivity analysis / Power: sample size against effect size"
- problem: "If we had used the two-sample design, the relevant noise would be the standard deviation of single days, about 580 births on Fridays instead of 267, and every sample size would grow by a factor $(580/267)^2 \approx 4.7$." A two-sample comparison of means has variance $\sigma_1^2/n + \sigma_2^2/n$, so the noise to compare with $\sigma_d^2$ is $\sigma_1^2+\sigma_2^2$, not $\sigma_1^2$. With the Friday data (sd of the 13ths 580, sd of the controls 585, sd of differences 267) the factor is $(580^2+585^2)/267^2 \approx 9.5$. Cross-check: `TTestIndPower` needs about 328 days per group for a 1% drop, against 36 pairs, a factor of about 9.
- fix: "the variance to beat would be $s_1^2 + s_2^2$ (about $2 \times 580^2$) instead of $267^2$, and every sample size would grow by a factor of about $(580^2 + 585^2)/267^2 \approx 9.5$ (in each group)." Or compute it in the cell.

### The protocol's 0.021 and 0.866 are the full design with futility, which the notebook reproduces
- severity: should
- location: cell 28 (power curve comment) and cells 41/42
- problem: Cell 28 says "(The protocol's own figures for this rule are computed with its Bayesian model and differ slightly from our plain binomial numbers; we do not try to reproduce them.)" The brief records that protocol Table 7 prints 0.021 and 0.866. The exact computation of the whole sequential design with the success and futility boundaries gives 0.02097 and 0.8656, and cell 41 prints 0.0210 and 0.866. So the protocol figures are the operating characteristics of the whole design, they are reproduced exactly, and they are not "for this rule" alone (that would be 0.012 and 0.874). As written, the reader is told that a match is impossible when the notebook has one two cells later.
- fix: Delete the parenthesis in cell 28. In cell 42 add: "These are exactly the numbers in the protocol's Table 7 (0.021 and 0.866), so the protocol's operating characteristics are this binomial calculation of the whole design." Check the protocol Table 7 caption first to confirm it refers to the whole design.

### "This is why the protocol needed 164 cases instead of 154" does not follow
- severity: should
- location: cell 42 (and cell 30, "The extra cases in the protocol leave room for the four interim looks")
- problem: With the interim looks and futility stops, the design at 164 cases has power 0.866, below the 90% that 154 cases give in a single-look design. The extra 10 cases therefore did not buy back the cost of the looks; the 164 comes from the protocol's Bayesian success criteria, not from a calculation that the text shows.
- fix: Say that the interim looks and futility stops cost power (0.884 -> 0.866, below the single-look 0.908 at 154 cases) and that the protocol's choice of 164 cases with these boundaries still gives somewhat less than 90% in this binomial calculation. Drop the causal "it is why".

### Exercise 8 asks to verify a bound that holds with equality
- severity: should
- location: cell 107, exercise 8 (and cell 48, "exercise 8 asks you to check the average")
- problem: "verify that the *average* false fraction of Benjamini–Hochberg is below $0.045$." With independent, exactly uniform null p-values (one-sample t-tests on normal data) BH has FDR exactly $m_0\alpha/m = 0.045$. The average over 200 screens will be above 0.045 about half the time, so the student is asked to "verify" something that fails by chance.
- fix: "verify that the average false fraction is close to $m_0\alpha/m = 0.045$ (for independent tests the bound holds with equality), and give a standard error for your average."

### Mendel's 84-df probability: reported value differs from the recomputed one
- severity: should
- location: cell 60, Mendel history box
- problem: "As reported by Pires and Branco (2010), Fisher's total over all of Mendel's experiments, 84 degrees of freedom, gave a probability of a fit this good of about 7 in 100,000". Fisher's table (as reproduced by Pires and Branco) gives P(exceed) = 0.99993 for $\chi^2 = 41.6056$ on 84 df; today `stats.chi2.sf(41.6056, 84)` = 0.99997, i.e. about 3 in 100,000. Attributing it to the source protects the text, but a reader who checks will find a factor of two.
- fix: Add a short clause: "(Fisher's tables gave 0.99993; a modern computation of $P(\chi^2_{84} \ge 41.6)$ gives 0.99997, about 3 in 100,000.)" or say "a few in 100,000".

### Fisher two-sided p compared with a one-sided binomial p
- severity: should
- location: cell 59, comment 2
- problem: "It gives $p = 1.7 \times 10^{-38}$, close to our conditional binomial $1.4 \times 10^{-38}$ for VE = 0 (the binomial used follow-up time, Fisher's test uses head counts)." The Fisher p is two-sided (comment 3 says so) and the binomial one is one-sided. The two-sided binomial would be about $2.7\times10^{-38}$. The reason given for the difference omits the sidedness.
- fix: Compare like with like: either use `fisher_exact(..., alternative="less")` or the two-sided binomial, and mention sidedness.

### Muddled sentence on p-value uniformity
- severity: should
- location: cell 65
- problem: "A p-value of 0.03 is not more 'likely to be a false alarm' than one of 0.3; under $H_0$ every value is equally likely." Read literally this suggests small and large p-values carry the same evidence, which is not the point and contradicts the next cell (under $H_1$ small values are more common).
- fix: "Under $H_0$ every value in $[0,1]$ is equally likely, so p = 0.03 is no rarer under $H_0$ than p = 0.73; it is small p-values being *more common under $H_1$* that makes them evidence."

### The interval "compatible with nothing outside that range" overstates
- severity: nit
- location: cell 22
- problem: "the data are compatible with efficacies from 90% to 98%, and with nothing outside that range." Values just outside the 95% interval have p slightly below 0.05; they are not incompatible in any strong sense.
- fix: "and values outside it are rejected at the 5% level."

### X^2 = Z^2 for 2x2 tables is asserted "as in the derivation above"
- severity: nit
- location: cell 57
- problem: "the test is the same as the two-sample z-test for proportions: $X^2 = Z^2$, as in the derivation above." The derivation above is for a two-category goodness-of-fit, not for a 2x2 independence table; the identity is true (and verified numerically in cell 58) but not derived.
- fix: "$X^2 = Z^2$ (a similar algebra to the one above; cell below checks it)".

### Tail exponent rounding
- severity: nit
- location: cells 55/56, 71
- problem: log10 p = -28,630.49, so p ≈ 3 x 10^-28,631. "$p \approx 10^{-28{,}630}$" is fine to order of magnitude.
- fix: optional: "about $3\times10^{-28{,}631}$" or "below $10^{-28{,}630}$".

### Simulation helpers depend on a global `looks`
- severity: nit
- location: cell 39
- problem: `simulate_looks` and `prob_declare_success` read the global array `looks`; exercise 6 and the AI tip in cell 43 ask the reader to change the looks, which silently requires redefining the global.
- fix: pass `looks` as an argument (`def simulate_looks(ve, looks, n_trials, rng)`), and loop over `len(success)` in `prob_declare_success`.

### Loop where the vectorised t-test is already in use
- severity: nit
- location: cell 66
- problem: `np.array([t_test_one_sample(s)[2] for s in samples])` loops 20,000 times while cells 45 and 103 use `stats.ttest_1samp(..., axis=1)`.
- fix: Keep the hand function for continuity but vectorise it (`x.mean(axis=-1)`, `x.std(ddof=1, axis=-1)`), or say why the loop is used.

### Missing axis label
- severity: nit
- location: cell 53
- problem: bar plot of births by weekday has no x label (categorical, so acceptable) and cell 27 power curve uses default figure size unlike its neighbours.
- fix: optional `plt.xlabel("day of the week")`.

### Peeking bounds in AI tip
- severity: nit
- location: cell 43
- problem: "the true value is between 0.025 (perfectly correlated tests) and 0.12 (independent tests)". Each look's exact size is below 0.025 (0.0186 at the final look), so with perfectly correlated tests the value would be the per-look size, not 0.025.
- fix: "between the size of a single look (at most 0.025) and 0.12".

## Writer response

- Two-sample inflation factor (blocking): fixed. The text now uses $s_1^2+s_2^2$, and a new cell computes the factor (9.5, from sd 580 and 585).
- Protocol 0.021 / 0.866: fixed. Removed the parenthesis in the power-curve cell. The multiple-testing text now says our full-design figures match the ones printed in the protocol, with no claim about the protocol's model.
- "Why 164 instead of 154": fixed. Dropped the causal claim. The text now says the looks cost power and that the full design at 164 ends slightly below the single-look 90% at 154.
- Exercise 8: fixed. It now asks to check that the average is close to 0.045 (equality for independent tests), with a standard error.
- Mendel 84 df: fixed. The box now gives Fisher's 0.99993 (via Pires & Branco) and the modern 0.99997.
- Fisher vs binomial sidedness: fixed. Fisher's exact test is now one-sided (`alternative="less"`, p = 1.3e-38) and compared with the one-sided binomial.
- p-value uniformity sentence: fixed with the suggested wording.
- Nits, all fixed: interval wording, the $X^2=Z^2$ "similar algebra, checked below", `looks` passed as an argument (AI tip and exercise 6 updated), vectorized p-value simulation, x label on the weekday plot, and the AI-tip bound changed to "size of a single look (at most 0.025)". I kept the tail exponent as $10^{-28{,}630}$, since it is fine to order of magnitude.
