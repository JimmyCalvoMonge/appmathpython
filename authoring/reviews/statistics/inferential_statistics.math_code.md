# Math and code review: Inferential Statistics

Scope of checks: I re-derived every derivation: E and Var of the mean, equation (1); the bias-variance decomposition, equation (2); E[s_n^2]; the MSE of s^2 and s_n^2; Markov's inequality and consistency; the z- and t-interval inversion, equations (3) and (5); T = Z / sqrt(V/(n-1)); T = z sqrt(n-1); the one-sided bound, equation (6), and its equivalence to a one-sided t-test; the clustered design effect 1 + (k-1) rho; and the exercise 4 answer c = 1/(n+1).

I re-executed the notebook in a fresh kernel outside the repo. All printed outputs reproduce exactly, there is nothing on stderr, and the run takes about 5 s.

I recomputed these independently:
- The Taylor SE in closed form for 2 PSUs per stratum, (sum_h (t_h1 - t_h2)^2)^(1/2) / sum w, gives 0.2866 / 0.2141. A JK2 jackknife over the 15 strata gives 0.2867 / 0.2141. Both round to the CDC's 0.3 / 0.2.
- All 15 strata have 2 PSUs for each sex, for height and for SBP. The design-based CIs are (174.454, 175.676) and (160.790, 161.703), with t_{0.975,15} = 2.1314. The design effects are 3.69 and 3.01.
- The ceramic lower bounds are 617.06 and 563.04, and the AI-tip rounded bars give 563.08. Batch 1 has 8.3% of bars below 600. Each lab has 30 bars per batch.
- P(|T_3| <= 1.96) = 0.855.
- For exactly normal samples with n = 16, the median/mean variance ratio is 1.445.
- The noncentral-t coverage under bias 0.25 sigma is 92.8 / 89.1 / 73.7 / 30.3 / 0.9 / 0.0%, and the simulation agrees.
- The cluster coverage approximation gives 90.5% and 75.0%.
- 242.8e6 / 5997 = 40,486.
- Exercise 6 needs roughly n of about 190 bars, so it is well posed but the answer is large.

The Neyman (1934) reference is correct: *JRSS* 97(4), 558–625. I also checked it against the brief's 1937 *Phil. Trans. A* 236, 333–380.

### "Down to 4.6%" for 30 degrees of freedom is wrong
- severity: blocking
- location: cell 48, "With 30 degrees of freedom the difference is down to 4.6%"
- problem: t_{30,0.025} / z_{0.025} = 2.0423 / 1.9600 = 1.042, so the t-interval is 4.2% wider, not 4.6%. The table printed just above (cell 47) shows the reader the inputs.
- fix: "With 30 degrees of freedom the difference is down to 4.2%".

### "This is the NHANES design effect of 3.69, isolated in a simulation" overstates the link
- severity: should
- location: cell 99
- problem: The simulation has equal weights, equal cluster sizes, one stage of clustering, and an unweighted mean. The NHANES design effect of 3.69 also contains the variance added by the unequal weights (the bubble in cell 64 says so) and the stratification. "Isolated" tells the reader that 3.69 is the clustering effect alone.
- fix: "This is the clustering part of the NHANES design effect, isolated in a simulation (the unequal weights add the rest)."

### "Correct for every sample size" needs the normality condition
- severity: should
- location: cell 93, "the t critical value is just as easy to compute and is correct for every sample size"
- problem: The t-interval is exact only for normal populations. The next two subsections of the same notebook show it failing (ceramic batch 1 at about 90% one-sided, SBP with lopsided misses). As written, the sentence contradicts them.
- fix: "... and, for a normal population, is exact for every sample size."

### Exercise 8 promises a "CDC comparison" for blood pressure that does not exist
- severity: should
- location: cell 105, exercise 8, "Repeat the CDC comparison for systolic blood pressure"
- problem: The brief found no CDC-published mean SBP for this cycle, so there is no published value to compare against. The reader will look for one. "Use the age table" also refers to the height table (cell 60). Explaining SBP needs SBP means by age group, which the reader has to build.
- fix: "Repeat the analysis for systolic blood pressure (the CDC publishes no mean SBP for this cycle, so compare the unweighted and the weighted results with each other) ... Build the age table of cell 60 for SBP and use it to explain why."

### The design effect uses the unweighted SD in its denominator
- severity: nit
- location: cell 65, `design effect {(se / se_srs)**2:.2f}`; cell 64 definition
- problem: The bubble defines the design effect as the variance of the estimate divided by the variance "a simple random sample of the same size would give". The population variance is estimated better by the weighted variance. With it, the design effects are 3.78 (men) and 3.04 (women) instead of 3.69 and 3.01. The conclusions do not change. The brief uses the same unweighted convention.
- fix: Either keep the numbers and say "relative to the naive SRS standard error $s/\sqrt{n}$ we computed", or compute the SRS variance with the weighted variance.

### Notation for the one-sided t critical value is inconsistent
- severity: nit
- location: cell 82 (AI tip) "$t_{0.05,4} = 2.132$" vs cell 79 "$t_{4,0.05} = 2.132$" and the definition $t_{n-1,\alpha}$
- problem: The order of the subscripts flips between the two cells.
- fix: Use $t_{4,0.05}$ in the AI tip.

### Equation (6) derivation writes an equivalence between two probability statements
- severity: nit
- location: cell 79, the display before equation (6)
- problem: "$P(\dots \le t_{n-1,\alpha}) = 1-\alpha \iff P(\mu \ge \dots) = 1-\alpha$". The equivalence holds between the *events* (as in the z-interval derivation of cell 31), not between two statements about probabilities.
- fix: Show the event equivalence $\frac{\bar X-\mu}{s/\sqrt n} \le t_{n-1,\alpha} \iff \mu \ge \bar X - t_{n-1,\alpha}\, s/\sqrt n$, then write "so $P(\mu \ge \bar X - t_{n-1,\alpha}\,s/\sqrt n) = 1-\alpha$".

### Batch 2's "conservative" bound is left unexplained
- severity: nit
- location: cell 88, "For the symmetric batch 2 the bound is, if anything, conservative (about 97%)"
- problem: Batch 2 is symmetric but heavy-tailed (excess kurtosis 2.1, min 345 and max 822 around a mean of 611). Symmetric heavy tails make t-intervals conservative. Without that, a reader might conclude that symmetry alone gives more than 95%.
- fix: Add "(batch 2 is symmetric but has heavy tails, which makes t-intervals a little conservative)".

### `lower_bound` has an awkward return type
- severity: nit
- location: cell 80
- problem: `np.atleast_2d` followed by `return bound if len(bound) > 1 else bound[0]` returns a scalar for a 2D input with a single row, and an array otherwise. It is extra logic that working along the last axis avoids.
- fix: `n = x.shape[-1]; return x.mean(axis=-1) - stats.t.ppf(level, df=n - 1) * x.std(axis=-1, ddof=1) / np.sqrt(n)`. This works unchanged for 1D and 2D inputs.

### Two different idioms for batches of permutations
- severity: nit
- location: cell 84, `rng.random((n_reps, len(batch1))).argsort(axis=1)`; compare cell 70, `rng.permuted(np.tile(...), axis=1)`
- problem: The argsort-of-uniforms trick is correct, but the reader has to work out why. The notebook already showed `rng.permuted` for the same purpose.
- fix: `draws1 = rng.permuted(np.tile(batch1, (n_reps, 1)), axis=1)` and then use `draws1[:, :m]`.

### Hard-coded "n = 4" and "$t_3$" in labels the text invites the reader to change
- severity: nit
- location: cells 43 and 49 (labels "simulated T, n = 4", `r"$t_3$"`); cell 50 "Change `n` to 6 or to 10 ... and rerun them"
- problem: After the suggested change the labels are wrong.
- fix: Use `f"simulated T, n = {n}"` and `rf"$t_{{{n - 1}}}$"`.

### `taylor_se` divides by zero on a stratum with a single PSU
- severity: nit
- location: cell 65, `m / (m - 1)`
- problem: Exercise 8 invites reuse on subsets. A subdomain with one PSU in some stratum gives a division by zero and a silent `nan`/`inf`. Every stratum has 2 PSUs for the variables used here, so it does not happen in this notebook.
- fix: Add one comment, "every stratum must have at least 2 PSUs (true for all subsets used here)", or assert it.

### "30 counties" are masked variance units
- severity: nit
- location: cell 64, "It first picks 30 counties (the primary sampling units, PSUs), grouped in 15 strata"
- problem: `stratum` and `psu` in the file are the *masked variance pseudo*-strata and pseudo-PSUs (SDMVSTRA, SDMVPSU), which NCHS builds to approximate the real design for variance estimation. The text implies that `taylor_se` uses the real counties.
- fix: Add half a sentence: "the public file gives masked versions of these, built for variance estimation, which is what we use below."

### Opening sentence counts "2,690 of them" among all adults
- severity: nit
- location: cell 0, "NHANES measured 2,690 of them, and 3,307 women"
- problem: "Them" refers to "US adults", so the sentence reads as 2,690 adults plus 3,307 women.
- fix: "NHANES measured 2,690 men and 3,307 women".

### Neyman 1934 reference title is truncated
- severity: nit
- location: cell 106, References
- problem: The full title is "On the Two Different Aspects of the Representative Method: The Method of Stratified Sampling and the Method of Purposive Selection". The volume, issue and pages, 97(4), 558–625, are correct. The cell 33 claim (theory of confidence intervals first presented in 1934 in a paper on survey sampling, set out in full in 1937) is accurate. Note that the v2 brief cites only the 1937 paper.
- fix: Give the full title (optionally with doi:10.2307/2342192).

### Panel y-axes unlabeled
- severity: nit
- location: cell 14
- problem: The three histogram panels have no y label (they show density).
- fix: `axes[0].set_ylabel("density")`.

## Writer response

- "Down to 4.6%" for 30 df (blocking): fixed, now 4.2%.
- "Isolated in a simulation" overstates the link: fixed. The text now says the simulation isolates the clustering part of the design effect and that the unequal weights add the rest.
- "Correct for every sample size" needs normality: fixed, now "for a normal population, is exact for every sample size".
- Exercise 8 promises a CDC comparison for SBP: fixed. The exercise now says the CDC publishes no mean SBP for this cycle, compares the unweighted and weighted results with each other, and asks the reader to build the age table for SBP.
- Design effect uses the unweighted SD (nit): fixed by stating the convention. The bubble now says the SRS variance is estimated with the naive s/√n computed above, and the numbers are kept.
- One-sided notation (nit): fixed. The AI tip was rewritten and uses $t_{4,0.05}$ and $t_{4,0.025}$.
- Equation (6) derivation (nit): fixed. It now shows the event equivalence, then the probability statement.
- Batch 2's conservative bound (nit): fixed. The text adds the heavy-tails explanation, and the excess kurtosis (2.09) is printed.
- `lower_bound` return type (nit): fixed, it now works along the last axis.
- Two permutation idioms (nit): fixed, the acceptance simulation now uses `rng.permuted(np.tile(...))`.
- Hard-coded n = 4 / t_3 labels (nit): fixed, both labels are now f-strings on `n`.
- `taylor_se` with a single-PSU stratum (nit): fixed with a comment stating the requirement.
- Masked PSUs (nit): fixed. The bubble now says the public file gives masked strata and PSUs built for variance estimation.
- Opening sentence "2,690 of them" (nit): fixed.
- Neyman 1934 title truncated (nit): fixed, full title given.
- Unlabeled panel y-axes (nit): fixed.
