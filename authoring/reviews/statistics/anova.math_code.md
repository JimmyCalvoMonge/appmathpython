# Math and code review: `src/statistics/anova.ipynb`

Checked against `authoring/briefs/statistics/anova_v2.md`. I re-ran these independently with the project `.venv` (SciPy 1.18.1): the pin ANOVA and Tukey, Welch, Games–Howell, throughput ANOVA and Tukey, noncentral-F power, the furnace one-way, crossed and nested F tests, the false-alarm rate of the pseudo-replicated test, the ceramic two-way models with batch and lab, SiRstv in float32, and exercises 1, 3 and 7. The derivations of equations (1), (3) and (4), the balanced-case F theorem, the Tukey HSD formula (7), the run-mean variance argument and the expected mean squares in the furnace bubble are all correct. The furnace numbers match NIST: F = 5.374, 25.41, 9.78, zone F(3,60) = 0.520 and F(3,84) = 2.517. The exact false-alarm rate of the pseudo-replicated test is 0.634 (it is 4.73 × F(3,84)), against 0.635 simulated. Lab caveat: p = 0.0509 for 480 bars with batch and lab, and 0.045 within batch 1 with lab. The notebook quotes only 0.051, correctly, for "the last model".

### NIST's 30.0094 comes from single precision, not rounding
- severity: should
- location: cell 26
- problem: "the tiny difference in the fourth decimal is rounding in NIST's software" is a guess, and the evidence points to a different cause. Two-pass sums of squares computed in float32 on the data in inches give F = 30.00937. That is exactly NIST's 30.0094.
- fix: "NIST reports F = 30.0094. Computing the same sums of squares in single precision (float32) gives 30.0094, so the difference is floating-point precision in NIST's software. Exercise 4 returns to this." This also ties the passage to the SiRstv exercise.

### Post-hoc power from the observed effects is circular
- severity: should
- location: cells 50–52, equation (9) power loop
- problem: the code plugs the observed means and MSW into λ and concludes: "With 3 days per machine the test had only a 57% chance ... so a result just above 5% is not surprising." This "observed power" is a monotone function of the observed p-value: at p ≈ 0.05 it is about 50% by construction. The estimated λ is also biased upward, because E[SSB/σ²] = (k−1) + λ. The text itself says power "should be done *before* a study", which contradicts this use.
- fix: State a design-relevant difference instead, e.g. "suppose the true means are 590, 615 and 545 parts/day and σ ≈ 29". Or keep the observed values and add one sentence saying that power computed from the observed effect only restates the p-value, so it is useful for planning the next study, not for explaining this one. Remove "so a result just above 5% is not surprising".

### "Real but more modest" at p = 0.051 contradicts the throughput lesson
- severity: should
- location: cell 71, last paragraph
- problem: For throughput (p = 0.0547) the notebook says that the number "does not quite" confirm significance. For the ceramic interaction with lab added (p = 0.051) it says "the evidence for it is real but more modest". The two readings are inconsistent. The paragraph also omits the furnace lesson. Bars are subsamples of a lab × treatment run: in batch 1, lab-within-treatment F(8, 224) = 1.85, p = 0.069. Adding lab as a fixed block is not the "average to the experimental unit" remedy the notebook taught. On the 16 batch-1 lab × treatment means the interaction gives p = 0.085. On the 32 means with batch as a block it gives p = 0.016.
- fix: "... weakens to p = 0.051, at the edge of the 5% level. The bars of one lab and treatment are also not fully independent replicates: as in the furnace, the lab × treatment run is the experimental unit (exercise 10)." Optionally quote p = 0.016 for the 32 unit means with batch.

### AI tip check (a) does not work with `two_way_anova`
- severity: should
- location: cell 64, "How to check it (a)"
- problem: "run `two_way_anova` on the 84 zone averages ... the zone F must equal 0.52". With one value per cell, the residual has df 0 and SS 0, so every F and p in the returned table is NaN (verified). The reader has to divide by hand: 152.115 / 292.515 = 0.520.
- fix: "... and divide the zone mean square by the run × zone mean square of the table (the residual has 0 df here). The result must be 0.52."

### Exercise 8: the pseudo-replicated test does not exist with 1 wafer per zone
- severity: should
- location: cell 75, exercise 8
- problem: "use 1, 2, 4 and 8 wafers per zone". With 1 wafer, MS_wafer has 0 degrees of freedom, so the code divides by zero.
- fix: Use 2, 4 and 8 wafers. The expected false-alarm rates are 0.63, 0.82 and 0.92, from (σ_w² + mσ_rz²)/σ_w² × F(3, 84(m−1)). Optionally add a note on why m = 1 is impossible.

### Exercise 3: `f_statistic_batch` returns F, not MSB
- severity: nit
- location: cell 75, exercise 3
- problem: "use `f_statistic_batch` (or `one_way_anova`) to estimate E[MSB]". `f_statistic_batch` returns only F. (The target is E[MSB] = 1.36² + 10 = 11.85.)
- fix: Ask for `one_way_anova`, or ask the reader to change `f_statistic_batch` so it also returns MSB.

### Tukey framed as a gated second step, then used without the gate
- severity: nit
- location: cell 10 ("ANOVA is the first step and Tukey's method ... the second") and cell 52
- problem: Cell 10 presents Tukey as a step that follows a significant F. Cell 52 then reports a Tukey pair at p = 0.048 when F has p = 0.055. Tukey controls the familywise error on its own and does not need the F gate. Saying so would explain the disagreement.
- fix: In cell 52 add: "Tukey's method controls the familywise error by itself, without a preliminary F test, and it targets pairs, while F spreads its power over all contrasts."

### "Exactly α" for Tukey needs "under the complete null"
- severity: nit
- location: cell 34, after equation (7)
- problem: "The chance of any false alarm among all pairs is exactly α for balanced data" holds when all the means are equal. Under partial nulls it is at most α.
- fix: "exactly α when all means are equal, and at most α otherwise".

### DATA_SOURCES.md lacks the five NIST files
- severity: should
- location: `src/statistics/data/DATA_SOURCES.md`
- problem: There are no entries for `nist_machine_screw_diameters.csv`, `nist_machine_screw_throughput.csv`, `nist_furnace_oxide_thickness.csv`, `nist_ceramic_strength.csv` or `nist_strd_sirstv.csv`, which CONVENTIONS requires.
- fix: Paste the entry blocks from the brief.

### "Levene" is the median-centred (Brown–Forsythe) version
- severity: nit
- location: cells 38–39
- problem: `stats.levene` uses `center='median'` by default. The output W = 14.40 matches the brief's median version.
- fix: Add "(SciPy's default, centred at the median, also called Brown–Forsythe)".

### Unnecessary string conversion
- severity: nit
- location: cell 60
- problem: `fz = furnace.assign(run=...astype(str), zone=...astype(str))` has no effect on `two_way_anova`, which groups by the column values and labels its rows by the column names.
- fix: Call `two_way_anova(furnace, "run", "zone", "thickness_angstrom")` directly.

### Magic constant in the power cell
- severity: nit
- location: cell 51
- problem: `sums_of_squares(tp_groups)[1] / 6` hard-codes N − k.
- fix: Take the value from `one_way_anova(tp_groups).loc["Within groups", "MS"]`.

### Reference to "decomposition (8)"
- severity: nit
- location: cell 59 ("the two-way decomposition (8)") and the `two_way_anova` docstring
- problem: Equation (8) is the model. The SS decomposition in cell 45 is not numbered.
- fix: Number the decomposition (10) and cite it, or write "the model (8) and its decomposition".

### Symbol reuse: α
- severity: nit
- location: equation (8)
- problem: α_i denotes main effects, while α is also the significance level throughout the notebook.
- fix: Leave it as is but add a note, or rename the effects (e.g. a_i and b_j).

### NIST's reason for lumping zone
- severity: nit
- location: cell 61 ("That is also why NIST lumps zone into a single 'location within run' term")
- problem: This states NIST's motivation, which NIST does not give.
- fix: "This is consistent with NIST's choice to lump zone into ..."

## Writer response

- NIST's 30.0094 / single precision (should): fixed. New code cell recomputes F in float32 (30.0094), text attributes the gap to floating-point precision and points to exercise 4.
- Post-hoc power is circular (should): fixed. Kept the loop but added that observed power only restates the p-value and that observed effects are biased upward; reframed as planning the next study; removed "not surprising".
- p = 0.051 "real but more modest" (should): fixed. Now "at the edge of the 5% level", with a code cell producing p = 0.0509, and the bars-as-subsamples link to the furnace; exercise 10 does the averaging.
- AI tip check (a) NaN (should): fixed. Uses `smf.ols("thickness_angstrom ~ C(run) + C(zone)", data=zone_avg)` or `ms_f["zone"] / ms_f["run x zone"]`.
- Exercise 8 with 1 wafer (should): fixed. Uses 2, 4, 8 wafers and asks why 1 is impossible.
- DATA_SOURCES.md (should): rejected for this writer; the coordinator owns that file.
- Exercise 3 f_statistic_batch (nit): fixed, now asks for `one_way_anova`.
- Tukey gate (nit): fixed, the throughput paragraph explains that Tukey controls the familywise error without a preliminary F test; cell 10 no longer calls Tukey a gated second step.
- "Exactly α" (nit): fixed ("when all the means are equal, at most α otherwise").
- Levene median (nit): fixed (Brown–Forsythe note).
- String conversion (nit): fixed, removed.
- Magic constant (nit): fixed, reads MS from `one_way_anova`.
- Decomposition (8) (nit): fixed, the decomposition is now equation (10) and cited.
- α reuse (nit): fixed with a one-line note.
- NIST's reason for lumping (nit): fixed ("consistent with NIST's choice").
