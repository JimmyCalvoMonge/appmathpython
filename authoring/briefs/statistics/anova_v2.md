# Brief v2: Analysis of Variance (`src/statistics/anova.ipynb`, BOOK_MAP 1.4)

The main thread is now a factory floor, not a 1920s potato field. All three main datasets come from the NIST/SEMATECH *e-Handbook of Statistical Methods*. They are real industrial measurements, in the public domain, and each comes with NIST's own published ANOVA tables, which the notebook can reproduce. Fisher and Rothamsted appear only in one short history box.

| Role in the notebook | Dataset | What it teaches |
|---|---|---|
| Main thread: one-way ANOVA, F, sums of squares, Tukey, assumptions | Machine shop: 180 steel pins from three automatic screw machines (AMD, via NIST) | "Which machine do we replace?" Group means differ hugely. Variances differ too, which is the assumption check that matters here. |
| Small-sample contrast | The same shop's daily throughput: 3 days × 3 machines | With n = 3 per group, an obvious-looking difference gives p = 0.055. This is a lesson about power. |
| Pseudo-replication, nested data, interaction with a random factor | Semiconductor oxide furnace: 21 runs × 4 zones × 2 wafers (AMD, via NIST) | Two wafers in the same zone of the same run are not independent replicates. Treating them as independent inflates F about 4.7-fold and gives a 64% false-positive rate. |
| Two-way ANOVA with a visible interaction | NIST ceramic grinding experiment: 480 silicon nitride bars | Table speed × wheel grit: coarse/fine grit matters only at the fast table speed. |
| Optional "check your code" | NIST StRD `SiRstv` (silicon resistivity, 5 instruments) | Certified ANOVA values to 15 digits, a non-significant result, and a floating-point lesson on how to compute sums of squares. |

---

## Story

### Main story: three screw machines, and money for one replacement

**The setting (NIST e-Handbook §3.5.2, "Machine Screw Case Study").** A machine shop has three automatic screw machines that produce various parts. It has the capital to replace one of them. The quality-control department was asked to recommend which one. The study followed one of the most common parts: a steel pin of diameter **0.125 ± 0.003 inch** (so the specification is 0.122 to 0.128 in). In the handbook's words, the goal is to find "which machine is least stable". Stability means "a constant variance about a constant mean". If all three machines are stable, the machine with the highest variability and lowest throughput is replaced.

**Sampling plan (verbatim facts).** The study ran during a three-day production run of that part. The team suspected a time-of-day effect, since machines sometimes perform worse in the morning when first started. So they sampled **10 parts, twice a day (AM and PM), for three days, from each of the three machines**. That gives 3 × 3 × 2 × 10 = 180 diameters. Parts were measured with a standard micrometer, recorded to 0.0001 inch. Daily throughput was read from the machines' part counters. One operator ran all three machines at the same time, all machines took barstock from the same source, and the same type of tool insert was used on all three.

**Who.** The data file credits "Barry Hembree, AMD" (the header spells it both "Hembre" and "Hembree"; use Hembree). AMD is Advanced Micro Devices. The case study is in the "Production Process Characterization" chapter of the NIST/SEMATECH e-Handbook.

**What NIST found (§3.5.2.2 to §3.5.2.5).**
- Box plots: location differs clearly by machine. Machine 2 has the smallest median and machine 1 the largest. Machines 1 and 2 have comparable spread, and machine 3 has larger spread. Day, time of day and sample number show nothing.
- ANOVA with all four factors: only machine is significant (table below).
- One-way ANOVA on machine: F = 30.0094, p = 6.0e-12.
- Throughput: machine 3 is lowest. The throughput ANOVA gives F = 4.9007, p = 0.0547.
- **Final conclusions (paraphrased closely).** Machines 1 and 2 had about the same variability but significantly different locations. An interview with the operator revealed that he knew machine 2 was not set correctly. He did not change the settings because he knew a study was being conducted and was afraid of affecting the results. Machine 3 had more variation and lower throughput, and the operator said it had to be taken down several times for minor repairs. **The team recommended replacing machine 3.**

**Why it is a good main thread.** It is the question an engineer actually meets: "Are these three machines different, and in what way?" ANOVA answers the location question decisively. But the decision rests on the variance (machine 3) and on an off-centre setting (machine 2), and the residual and assumption checks reveal both. The story also has a human twist (the operator who would not fix machine 2 during the study) and a power lesson (the throughput test).

**Numbers the notebook can quote (all re-verified from the CSV):**
- Machine means (in): 1: 0.124887, 2: 0.122968, 3: 0.124022. Standard deviations (in): 0.001146, 0.000924, 0.001836. Machine 3's SD is about twice machine 2's.
- Out-of-spec pins (outside 0.122–0.128 in): machine 1: 0 of 60; machine 2: 10 of 60, all below 0.122 (the mis-set machine); machine 3: 10 of 60, all below 0.122 (the unstable machine). Overall min 0.1202, max 0.1279.
- Throughput (parts/day): machine 1: 576, 604, 583; machine 2: 657, 604, 586; machine 3: 510, 546, 571.

### Pseudo-replication story: the oxide furnace (NIST e-Handbook §3.5.1, "Furnace Case Study")

**The process (verbatim facts).** In a semiconductor process flow, an oxide film is grown on silicon wafers in a furnace. A cassette of wafers is placed in a quartz "boat", and the furnace holds four boats, one per **zone** (a region of the furnace tube). The zones in the middle of the tube grow oxide a little differently from those at the ends, and the recipe has temperature offsets to reduce this. The goal was to check that the process can consistently grow a film of **560 Å ± 100 Å** (spec limits 460 and 660), and to find the important sources of variation for a process-control strategy.

**Sampling plan.** The process was monitored for one day (three shifts), **21 runs**. In each run, cassettes were randomly assigned to zones. After processing, **2 wafers were taken from each of the 4 zones**: 21 × 4 × 2 = 168 thickness values in ångströms. (The handbook's text says "measure two sites on each wafer", but the data file has one value per wafer and the variance-component equations use "2 wafers measured at 4 furnace locations for 21 runs". Follow the data file.) The measurement equipment is accurate to 0.5 Å. Data also credited to Barry Hembree, AMD.

**What NIST found.** Mean 563.04 Å, SD 25.38 Å, so the process is capable. NIST ran a **nested** ANOVA (zone within run) and split the variance into components: run-to-run 47%, zone-within-run 34%, wafer-to-wafer within a zone 18%. Conclusion: "both run-to-run and zone-within-run are significant sources of variation", and the control strategy should take this into account.

**The lesson the notebook should build from it (our analysis, checked).** In NIST's table the run effect is tested against the **zone-within-run** mean square (F = 5.374), not against the wafer-to-wafer mean square. That is the correct choice. The two wafers that sit side by side in one boat, in one zone, in one run, share everything except a tiny local difference. They are subsamples of one experimental unit (the zone-in-a-run), not independent replicates.
- Correct: F(20, 63) = 3072.11 / 571.66 = **5.37**, p = 1.4e-7. This is exactly the same F as a plain one-way ANOVA on the 84 zone averages (average the two wafers first, then run `f_oneway` by run). That is the simplest way to teach it.
- Pseudo-replicated: F(20, 84) = 3072.11 / 120.89 = **25.41**, p = 1.9e-27. It is the same data, but F is 4.7 times larger and p is twenty orders of magnitude smaller.
- One-way ANOVA on all 168 wafers as if independent: F(20, 147) = 9.78, p = 2.1e-18.
- **The question an engineer would ask: "Do the zones differ?"** This matters because the recipe has zone temperature offsets. Zones are crossed with runs, and the zone pattern changes from run to run (run × zone interaction F = 4.84, p = 3e-11). So the honest error for zones is the run × zone mean square (60 df). Correct: F(3, 60) = 0.52, p = 0.67. Pseudo-replicated (against wafer-to-wafer): F(3, 84) = 2.52, p = 0.064, which a hurried engineer might report as "borderline, adjust the offsets".
- **Simulation (ours, seed 0, 4000 replicates).** Generate data with NIST's variance components and *no* zone effect. The pseudo-replicated zone test rejects at the 5% level **64%** of the time. The correct test rejects 5.0% of the time. A few lines of NumPy reproduce this, and it is the strongest single result for the section.

This dataset also gives the two-way-with-interaction idea in an unusual form: an interaction with a *random* factor (run) decides which mean square is the right denominator. Keep the full mixed-model theory out. Expected mean squares belong in a learning bubble at most.

### Two-way ANOVA with interaction: grinding ceramic bars (NIST e-Handbook §1.4.2.10, "Ceramic Strength")

**Who and why.** The data were collected by **Said Jahanmir of the NIST Ceramics Division in 1996**, for a NIST/industry ceramics consortium on strength optimization. The material is sintered/bonded **silicon nitride** (NIST writes "bonded Si nitrate", a typo). The full study was analysed by **Lisa Gill and James Filliben** of the NIST Statistical Engineering Division. Grinding (machining) leaves surface cracks that weaken ceramic parts. NIST SP 996 (Quinn, Ives, Jahanmir) reports that grinding flaw size correlated with grinding direction and wheel grit size, so the question "which grinding settings keep the part strong?" is a real one.

**Design.** The full study has 960 bars. The NIST case study and our file use the 480 bars ground in the **longitudinal** direction. Primary factors, each at 2 levels coded −1/+1: **table speed** (0.025 and 0.125), **down feed rate** (0.050 and 0.125) and **wheel grit size** (150 and 80). NIST gives the numeric levels without units and does not state which numeric level is coded −1. Nuisance factors are **batch** of bars (2) and **lab** (8).

**What NIST found.** A strong batch effect: batch 1 mean 689.0, batch 2 mean 611.2, about 75 units, consistent across labs. The lab effect is minor ("reasonable to treat the labs as homogeneous"). The most important factors differ between batches. Batch 1: table speed effect −30.77, table speed × wheel grit interaction −20.25, table speed × feed 9.7, grit −7.18. Batch 2: down feed 18.22, table speed × grit −16.71. "The batch effect (of approximately 75 units) is the dominant primary factor."

**The interaction to show (batch 1, 60 bars per cell, our calculation):**

| mean strength | grit code −1 | grit code +1 |
|---|---|---|
| table speed −1 (slow) | 697.85 | 710.92 |
| table speed +1 (fast) | 687.33 | 659.90 |

At slow table speed the grit setting barely matters, and the +1 grit is even slightly stronger. At fast table speed the +1 grit costs about 27 units. The lines cross in an interaction plot, and the effect "of grit" cannot be stated without saying at which speed. The same pattern appears in batch 2 (−16.71) and in the pooled data.

### History box (short): Fisher, Rothamsted, and where "F" came from

Reuse these facts, all verified in the first brief (`authoring/briefs/statistics/anova.md`):
- Ronald A. Fisher (1890–1962) worked at Rothamsted Experimental Station (Harpenden, UK) from 1919 to 1933. He was hired to extract information from the long-running field experiments (Broadbalk has grown wheat every year since 1843).
- 1918: Fisher introduces the word *variance*. 1923: Fisher & Mackenzie, "Studies in Crop Variation II" (*J. Agric. Sci.* 13, 311–320), usually credited with the first ANOVA table, on T. Eden's 1922 potato trial. Winifred Mackenzie did the computing. 1925: *Statistical Methods for Research Workers* brings ANOVA to a wide readership.
- Fisher tabulated $z = \tfrac12\ln(s_1^2/s_2^2)$, not F. George W. Snedecor tabulated the variance ratio in 1934 and named it F in Fisher's honour.
- Tukey's pairwise method: J. W. Tukey, "Comparing individual means in the analysis of variance", *Biometrics* 5 (1949) 99–114. Tukey–Kramer for unequal sizes: Kramer (1956).
- The 1923 potato data were themselves split-plot, with patches inside varieties: Fisher had to deal with the same "which error term?" question that the furnace data raise.
- **Pseudo-replication, the word.** Stuart H. Hurlbert, "Pseudoreplication and the Design of Ecological Field Experiments", *Ecological Monographs* 54(2), 187–211, June 1984 (doi:10.2307/1942661, checked on Crossref). Hurlbert coined the term while reviewing ecology papers that treated subsamples as replicates. One sentence is enough.
- Optional sensitivity note, as in the first brief: Fisher was also a prominent eugenicist. A single factual sentence suffices if a Fisher image is used.

### Sources (story)
- NIST/SEMATECH e-Handbook, Machine Screw Case Study: https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc52.htm (subpages ppc521 background and data, ppc523 ANOVA, ppc524 throughput, ppc525 conclusions).
- Furnace Case Study: https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc51.htm (ppc511 background, ppc514 nested ANOVA and variance components, ppc515 conclusions). NIST's R code for it uses `aov(thickness ~ run + Error(run/zone))`: https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc511.r
- Ceramic Strength Case Study: https://www.itl.nist.gov/div898/handbook/eda/section4/eda42a.htm (eda42a1 background, eda42a3 batch, eda42a4 lab, eda42a5 primary factors and interaction effects).
- NIST SP 996 on grinding flaws in silicon nitride (context only): https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication996.pdf
- NIST StRD `SiRstv`: https://www.itl.nist.gov/div898/strd/anova/SiRstv.html and https://www.itl.nist.gov/div898/strd/anova/SiRstv_info.html
- Hurlbert (1984), metadata via Crossref: https://api.crossref.org/works/10.2307/1942661
- History facts: see the Sources list of the first brief.

---

## Data

All files are in `src/statistics/data/`. I converted each from NIST's Dataplot `.DAT` file with a short script (read as text only, not stored in the repo), and recomputed every reference result below from the CSVs with SciPy 1.18.1 and statsmodels 0.15.0 (the project `.venv`).

**License for all NIST files.** The NIST/SEMATECH e-Handbook and the StRD are works of the U.S. National Institute of Standards and Technology. NIST's policy: "information presented on NIST sites are considered public information and may be distributed or copied", and appropriate credit is requested (https://www.nist.gov/oism/copyrights). Treat them as public domain in the U.S., with credit to NIST/SEMATECH and, for the machine and furnace data, Barry Hembree (AMD).

### `nist_machine_screw_diameters.csv` (main dataset, 180 rows)

| column | meaning |
|---|---|
| `machine` | screw machine 1, 2, 3 |
| `day` | day of the three-day run, 1–3 |
| `time_of_day` | `AM` or `PM` sampling session (file code 1 = AM, 2 = PM) |
| `sample` | part number within the session, 1–10 |
| `diameter_in` | pin diameter in inches (spec 0.125 ± 0.003), micrometer reading to 0.0001 in |

**Reference results.** NIST's values (§3.5.2.3) are given first, with ours in brackets.

All four factors as main effects:

| Source | df | SS | MS | F | p |
|---|---|---|---|---|---|
| Machine | 2 | 0.000111 | 0.000055 | 29.3159 [29.3162] | 1.3e-11 |
| Day | 2 | 0.000004 | 0.000002 | 0.9884 | 0.37 |
| Time | 1 | 0.000002 | 0.000002 | 1.2478 [1.2481] | 0.27 |
| Sample | 9 | 0.000009 | 0.000001 | 0.5205 | 0.86 |
| Residual | 165 | 0.000312 | 0.000002 | | |
| Corrected total | 179 | 0.000437 | | | |

One-way by machine: NIST gives F = **30.0094**, p = 6.0e-12 [ours: F = 30.00970, p = 5.99e-12]. NIST's level means 0.124887 / 0.122968 / 0.124022, SE 0.00018, 95% CI (0.12454, 0.12523), (0.12262, 0.12331), (0.12368, 0.12437) [ours identical]. NIST's F is about 3e-4 lower than ours in the fourth decimal, most likely rounding in Dataplot. Do not chase it, but it pairs well with the SiRstv precision note.

Full precision (ours): grand mean 0.1239589 in. SSB = 1.107548e-4, SSW = 3.266210e-4, SST = 4.373758e-4, MSW = 1.845316e-6 (pooled SD 0.001358 in). $R^2$ = 0.2532. The 5% critical value is F(2, 177) = 3.047.

Tukey HSD (`scipy.stats.tukey_hsd`, 95%): q crit = 3.3426, HSD = 0.000586 in.
- 1 − 2: 0.001918, p = 2.3e-12, CI (0.001332, 0.002505)
- 1 − 3: 0.000865, p = 0.0018, CI (0.000279, 0.001451)
- 3 − 2: 0.001053, p = 1.0e-4, CI (0.000467, 0.001640)

All three pairs differ.

Assumption checks:
- Levene (median) W = 14.40, p = 1.6e-6. Levene (mean) p = 1.4e-6. Bartlett χ² = 29.83, p = 3.3e-7. **Equal variances fail.** Machine 3's SD is 1.99 times machine 2's.
- Shapiro–Wilk on residuals W = 0.9968, p = 0.97, so normality is fine.
- Welch's ANOVA (`f_oneway(..., equal_var=False)`): F = 51.34, p = 1.6e-16.
- Games–Howell (`tukey_hsd(..., equal_var=False)`): all three pairs still significant (1 vs 3 p = 0.007).
- Kruskal–Wallis H = 50.99, p = 8.5e-12.

The conclusion about means is robust. The variance failure is itself the finding that sends machine 3 to the scrap yard.

Indicator regression (`ols('diameter_in ~ C(machine)')`): intercept 0.124887 (machine 1 mean), machine 2 −0.001918, machine 3 −0.000865. The model F equals the ANOVA F, which gives the forward link to 1.5.

Nested check (is the 10-parts-per-session structure a pseudo-replication problem here?): sessions within machine F(15, 162) = 0.435, p = 0.97. A one-way ANOVA on the 18 session means gives F(2, 15) = 65.7, p = 3.8e-8. The sessions do not vary beyond part-to-part noise, so treating parts as replicates is defensible for these data. Contrast this with the furnace.

### `nist_machine_screw_throughput.csv` (9 rows)

| column | meaning |
|---|---|
| `machine` | 1, 2, 3 |
| `day` | 1–3 |
| `parts_produced` | parts produced that day, read from the machine's part counter |

Source: the table in §3.5.2.4 (it is not in `MACHINE.DAT`). This is NIST data, public domain.

**Reference results (NIST, ours identical):** Machine SS 8216.89, df 2, MS 4108.45, F = **4.9007**, p = **0.0547**. Residual SS 5030.00, df 6, MS 838.33. Means 587.667 / 615.667 / 542.333, SE 16.717 each. Tukey (ours): 2 − 3 = 73.3, p = 0.048, CI (0.8, 145.9). 1 − 3 = 45.3, p = 0.21. 1 − 2 = −28.0, p = 0.50. NIST's text says the ANOVA "confirm[s] the statistical significance of the lower throughput of machine 3", but p = 0.055 does not do that at the 5% level. This is a good "read the number, not the sentence" moment, and a power lesson (3 days per machine).

### `nist_furnace_oxide_thickness.csv` (168 rows)

| column | meaning |
|---|---|
| `run` | furnace run 1–21 (one day, three shifts) |
| `zone` | furnace zone 1–4 (one boat per zone, cassettes randomly assigned) |
| `wafer` | wafer 1 or 2 within the zone in that run |
| `thickness_angstrom` | oxide film thickness in ångströms (target 560, spec 460–660) |

**Reference results.** NIST's nested ANOVA (§3.5.1.4); ours identical to the printed digits.

| Source | df | SS | MS | F | p |
|---|---|---|---|---|---|
| Run | 20 | 61,442.29 | 3,072.11 | 5.37404 | 0.0000001 |
| Furnace location [Run] | 63 | 36,014.5 | 571.659 | 4.72864 | 3.85e-11 |
| Within | 84 | 10,155 | 120.893 | | |
| Total | 167 | 107,611.8 | 644.382 | | |

Variance components (NIST): run 312.557 (47.44%, SD 17.68 Å), furnace location within run 225.383 (34.21%, SD 15.01 Å), within 120.893 (18.35%, SD 11.00 Å). Ours match.

Our additional results (for the pseudo-replication section):
- Run, correct (= one-way on the 84 zone means): F(20, 63) = 5.374, p = 1.39e-7. Run, pseudo-replicated (MS run / MS within): F(20, 84) = 25.41, p = 1.9e-27. One-way on all 168 wafers: F(20, 147) = 9.78, p = 2.1e-18.
- Crossed decomposition, `thickness ~ C(run) * C(zone)`: zone SS 912.69 (df 3, MS 304.23); run × zone SS 35,101.81 (df 60, MS 585.03); within SS 10,155 (df 84). Zone 3 + run × zone 60 = NIST's 63-df "location [run]" line.
- Zone, correct (MS zone / MS run×zone): F(3, 60) = 0.520, p = 0.670. Zone, pseudo-replicated (MS zone / MS within): F(3, 84) = 2.517, p = 0.064.
- Run × zone interaction (against within): F(60, 84) = 4.84, p = 2.9e-11.
- Simulation under no zone effect (variance components above, seed 0, 4000 replicates): false-positive rate of the pseudo-replicated zone test 0.637, correct test 0.050.
- Descriptives: mean 563.04 Å, SD 25.38 Å, min 487, max 634. Zone means 561.4 / 566.6 / 563.6 / 560.5. Run means range from 517.1 (run 3, NIST: "Run 3 seems to be an outlier") to 594.4 (run 7).

### `nist_ceramic_strength.csv` (480 rows)

| column | meaning |
|---|---|
| `run` | observation id from the full 960-bar study (only the longitudinal half is here) |
| `lab` | lab 1–8 |
| `bar` | bar id within lab, 1–30 (see the note below) |
| `batch` | bar batch 1 or 2 |
| `table_speed_code` | −1 / +1 (levels 0.025 and 0.125; mapping to the code not stated by NIST, presumably −1 = 0.025 = slow) |
| `down_feed_code` | −1 / +1 (levels 0.050 and 0.125) |
| `wheel_grit_code` | −1 / +1 (grit sizes 150 and 80; mapping not stated, so do not call either level "coarse" without hedging) |
| `treatment` | treatment number 1–8 (the 2³ combination) |
| `strength` | ceramic strength. **Unit not stated by NIST.** Values of 345–822 are typical of flexural strength in MPa for silicon nitride, but say "strength (units as recorded by NIST)" |

Origin: `JAHANMI2.DAT`, https://www.itl.nist.gov/div898/handbook/datasets/JAHANMI2.DAT. The original file has 16 columns. I kept the ones with documented meaning and dropped the plotting helpers (`Llab`, `Sblab`) and the constant direction column.

**Reference results.** NIST's effect estimates (difference of means at +1 and −1, §1.4.2.10.5); ours identical.
- Batch 1: X1 −30.77, X1·X3 −20.25, X1·X2 9.70, X3 −7.18, X2 1.38, X2·X3 0.04.
- Batch 2: X2 18.22, X1·X3 −16.71, X3 −14.71, X1 0.95.
- Batch means: 688.9987 (SD 65.5491, n = 240) and 611.1559 (SD 61.8543, n = 240). Overall mean 650.08, SD 74.64.

Two-way ANOVA, batch 1 only, `strength ~ C(table_speed_code) * C(wheel_grit_code)` (balanced, 60 per cell):
- table speed SS 56,796.2, F(1, 236) = 14.22, p = 0.0002
- grit SS 3,096.4, F = 0.78, p = 0.38
- interaction SS 24,612.7, F = **6.16**, p = **0.014**
- residual SS 942,402.0, MS 3,993.2

Cell means are in the Story table above. Levene across the 4 cells: p = 0.40. Shapiro on residuals: p = 2e-10, from a dozen low-strength bars (NIST notes the low outliers). Mention it; with 60 per cell, the F test is not much affected.

All 480 bars with batch as a block, `strength ~ C(batch) + C(table_speed_code) * C(wheel_grit_code)`: batch F(1, 475) = 185.8; table speed F = 6.81, p = 0.0093; grit F = 3.67, p = 0.056; interaction F = **10.47**, p = 0.0013. Without the batch block, the interaction is F(1, 476) = 7.54, p = 0.006: blocking on batch sharpens it.

Batch × table speed (another visible interaction): means 704.38 → 673.62 in batch 1, 610.68 → 611.63 in batch 2. Interaction F(1, 476) = 7.62, p = 0.006.

### `nist_strd_sirstv.csv` (optional, 25 rows)

| column | meaning |
|---|---|
| `instrument` | probing instrument 1–5 |
| `resistivity_ohm_cm` | bulk resistivity of a silicon wafer, ohm·cm. Each value is already the average of 6 centre-of-wafer readings (four-point DC probe, ASTM F84-93). Nominal 200 ohm·cm (neutron-transmutation-doped, phosphorus) |

Origin: https://www.itl.nist.gov/div898/strd/anova/SiRstv.dat (Ehrstein and Croarkin, unpublished NIST data; measured on 5 days).

**Certified values (NIST StRD).** Between instrument df 4, SS 5.11462616000000E-02, MS 1.27865654000000E-02, F 1.18046237440255E+00. Within df 20, SS 2.16636560000000E-01, MS 1.08318280000000E-02. $R^2$ 1.90999039051129E-01, residual SD 1.04076068334656E-01. Ours (`f_oneway`): F = 1.1804623744024, p = 0.349, agreeing to 12 digits.

Precision demo: in float32, the textbook formula $\sum y^2 - n\bar y^2$ returns SST = 0.25. The two-pass $\sum (y-\bar y)^2$ returns 0.267784. The exact value is 0.267783. The data have 3 constant leading digits (196.xxxx), which is why NIST rates the set as testing numerical accuracy.

### DATA_SOURCES entry blocks (for the coordinator to paste)

```
## nist_machine_screw_diameters.csv
- Origin: https://www.itl.nist.gov/div898/handbook/datasets/MACHINE.DAT (NIST/SEMATECH e-Handbook of Statistical Methods, §3.5.2 Machine Screw Case Study, https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc52.htm)
- Author / institution: Barry Hembree, AMD; NIST/SEMATECH e-Handbook
- License: U.S. Government work (NIST), public domain in the U.S.; credit NIST/SEMATECH
- Columns: machine (1-3); day (1-3); time_of_day (AM/PM); sample (1-10 within session); diameter_in (pin diameter, inches, spec 0.125 ± 0.003)

## nist_machine_screw_throughput.csv
- Origin: table in §3.5.2.4, https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc524.htm
- Author / institution: Barry Hembree, AMD; NIST/SEMATECH e-Handbook
- License: U.S. Government work (NIST), public domain in the U.S.
- Columns: machine (1-3); day (1-3); parts_produced (parts per day from the machine counter)

## nist_furnace_oxide_thickness.csv
- Origin: https://www.itl.nist.gov/div898/handbook/datasets/FURNACE.DAT (§3.5.1 Furnace Case Study, https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc51.htm)
- Author / institution: Barry Hembree, AMD; NIST/SEMATECH e-Handbook
- License: U.S. Government work (NIST), public domain in the U.S.
- Columns: run (1-21); zone (furnace zone 1-4); wafer (1-2 within zone and run); thickness_angstrom (oxide film thickness, Å)

## nist_ceramic_strength.csv
- Origin: https://www.itl.nist.gov/div898/handbook/datasets/JAHANMI2.DAT (§1.4.2.10 Ceramic Strength, https://www.itl.nist.gov/div898/handbook/eda/section4/eda42a.htm)
- Author / institution: Said Jahanmir, NIST Ceramics Division (1996); analysis by Lisa Gill and James Filliben, NIST
- License: U.S. Government work (NIST), public domain in the U.S.
- Columns: run (observation id in full study); lab (1-8); bar (bar id within lab); batch (1-2); table_speed_code, down_feed_code, wheel_grit_code (-1/+1 coded two-level factors; levels 0.025/0.125, 0.050/0.125, grit 150/80); treatment (1-8); strength (ceramic strength, units not stated by NIST). Longitudinal grinding direction only (480 of 960 bars)

## nist_strd_sirstv.csv
- Origin: https://www.itl.nist.gov/div898/strd/anova/SiRstv.dat (NIST Statistical Reference Datasets, ANOVA)
- Author / institution: James Ehrstein and M. Carroll Croarkin, NIST (unpublished NIST dataset)
- License: U.S. Government work (NIST), public domain in the U.S.
- Columns: instrument (probing instrument 1-5); resistivity_ohm_cm (bulk resistivity of a silicon wafer, ohm·cm; each value is the mean of 6 readings)
- Certified: between SS 5.11462616000000E-02 (df 4), within SS 2.16636560000000E-01 (df 20), F 1.18046237440255E+00, R² 1.90999039051129E-01, residual SD 1.04076068334656E-01
```

The old files (`fisher_potatoes_1925.csv`, `tooth_growth.csv`, `rothamsted_oats_1926.csv`, `plant_growth.csv`) stay where they are. The new notebook does not need them. `rothamsted_oats_1926.csv` (blocking, field map) can still serve as an exercise.

---

## Images

| file | source | author | license | suggested caption |
|---|---|---|---|---|
| `anova_cnc_swiss_screw_machine.jpg` (1200×900, downscaled from 4000×3000) | https://commons.wikimedia.org/wiki/File:CNC_Swiss_turn_001.jpg | Three-quarter-ten (Wikimedia Commons), photographed 28 Aug 2010 | CC BY-SA 3.0 (dual-licensed with GFDL 1.2+) | *Inside an automatic (CNC Swiss-type) screw machine: cutting tools around the spindle, coolant nozzles, and the chute where finished parts drop into a tray. Photo by Three-quarter-ten, CC BY-SA 3.0, via Wikimedia Commons.* |
| `anova_nist_tube_furnaces.png` (360×480) | https://www.nist.gov/laboratories/tools-instruments/nanofab-tool-sandvik-oxidation-furnaces (image credited "NIST") | NIST (CNST NanoFab) | U.S. Government work, public domain in the U.S.; credit NIST | *A stack of horizontal tube furnaces in the NIST NanoFab cleanroom, used to grow oxide films on silicon wafers. Wafers ride into each tube in quartz boats. Credit: NIST.* |
| reuse `anova_fisher_1913.jpg` (already in `_static/statistics/`) | https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG | unknown | public domain (see first brief) | *Ronald A. Fisher in 1913, six years before he joined Rothamsted. Public domain, via Wikimedia Commons.* |

Notes. The screw-machine photo is a modern CNC Swiss-type machine, not the specific (unidentified) machines in the AMD study, so the caption must not claim it is one of them. The NIST furnace photo is small and shows the loading end of an anneal/oxidation furnace stack. It is honest, but use it at about 300 px or skip it. The better figures for this notebook are code-generated:
- Box/strip plot of diameter by machine with the spec limits 0.122 and 0.128 drawn in.
- A "nesting tree" or heat map of the furnace data (run × zone, colour = zone mean, two dots per cell).
- The 2 × 2 interaction plot for the ceramic data.
- The simulated F distribution under pseudo-replication against the theoretical F(3, 84) and F(3, 60) curves.

Wikimedia's API rate-limited me during the search, so I did not find a Commons photo of an oxidation furnace. A Commons-licensed alternative may exist.

---

## Useful links

All opened and checked (HTTP 200, on topic) on 2026-11-27.

1. NIST/SEMATECH e-Handbook, Machine Screw Case Study (the main dataset, with NIST's own plots and ANOVA): https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc52.htm
2. NIST/SEMATECH e-Handbook, Furnace Case Study and the nested ANOVA page: https://www.itl.nist.gov/div898/handbook/ppc/section5/ppc51.htm and https://www.itl.nist.gov/div898/handbook/ppc/section2/ppc233.htm ("Two-Way Nested ANOVA")
3. NIST/SEMATECH e-Handbook 7.4.3 "Are the means equal?" and 7.4.7 "How can we make multiple comparisons?": https://www.itl.nist.gov/div898/handbook/prc/section4/prc43.htm , https://www.itl.nist.gov/div898/handbook/prc/section4/prc47.htm
4. Penn State STAT 502, Lesson 2 "ANOVA Foundations" (redirects to `/stat502/Lesson02`) and Lesson 5 "Multi-Factor ANOVA": https://online.stat.psu.edu/stat502/Lesson02.html , https://online.stat.psu.edu/stat502/Lesson05.html
5. SciPy `f_oneway` (has `equal_var=False` for Welch) and `tukey_hsd` (has `equal_var=False` for Games–Howell): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html , https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.tukey_hsd.html
6. NIST StRD ANOVA datasets (certified values to test your own code): https://www.itl.nist.gov/div898/strd/anova/anova.html

No video: I did not find one I could check end to end, so none is listed.

---

## AI tip ideas

1. **Why does F follow an F distribution, and what does it look like when the null is true?** Prompt: "Explain why, when three machines have the same mean diameter and normal errors with a common variance, MS_between/MS_within follows an F(2, 177) distribution. Derive E[MS_between] and E[MS_within]." What to look for: both expectations equal σ² under H0; MS_between gains $\sum n_i(\mu_i-\mu)^2/(k-1)$ otherwise; the chi-square and independence argument. **Check:** shuffle the `machine` labels 10,000 times, recompute F each time, and overlay the histogram on `scipy.stats.f.pdf(x, 2, 177)`. The permutation p-value of the real F = 30.0 should be 0 out of 10,000. The mean of the shuffled F values should be close to 177/175 ≈ 1.01.

2. **Which mean square goes in the denominator?** Prompt: "In a furnace study with 21 runs, 4 zones per run and 2 wafers per zone, which mean square should be the denominator of the F test for zone, and why? Write the expected mean squares." What to look for: the assistant should say "run × zone", because run is random and zone is crossed with it. Many answers default to the residual (within) mean square, which is the pseudo-replication mistake. **Check:** (a) average the two wafers and run a two-way ANOVA without replication on the 84 means; the zone F must equal MS_zone/MS_run×zone = 0.52. (b) Run the simulation from the brief: the test the assistant chose should reject about 5% of the time when no zone effect exists.

3. **ANOVA is regression on indicator variables.** Prompt: "Show that one-way ANOVA with 3 groups is the linear model $y = \beta_0 + \beta_1 D_2 + \beta_2 D_3 + \varepsilon$. What are the β's, and why does the regression F test equal the ANOVA F?" **Check:** build the design matrix with NumPy, solve least squares, and confirm $\hat\beta_0$ = mean of machine 1 (0.124887) and $\hat\beta_1$ = −0.001918. The regression F should equal `f_oneway`'s 30.0097. This is the forward link to 1.5.

Optional fourth: ask why Tukey's intervals are wider than three separate t-intervals, then check with a simulation of the family-wise error rate (three unadjusted t-tests on null data reject at least once about 12% of the time, Tukey about 5%).

---

## Notes for the writer

- **Order of the notebook.**
  1. Machine shop story.
  2. Box plot with spec limits.
  3. Decompose SS by hand with NumPy.
  4. F distribution, F test, and the match with NIST's 30.0094.
  5. Tukey.
  6. Residuals and assumptions: the variance surprise for machine 3, Welch.
  7. Throughput with n = 3 (power).
  8. Furnace pseudo-replication.
  9. Ceramic two-way interaction.
  10. Regression link.
  11. History box.

  SiRstv fits as a one-cell "test your implementation against certified values" check or as an exercise.
- **Units.** The pin data are in inches. Keep inches (the spec is in inches), and optionally give the mean differences in micrometres: 0.0019 in ≈ 49 µm. Squared inches give tiny SS values (1e-4). Either rescale to thousandths of an inch ("mils") for readable tables, and say so, or format with scientific notation. NIST prints SS rounded to 6 decimals, which hides almost everything.
- **The variance surprise is the real engineering lesson.** ANOVA's equal-variance assumption fails (Levene p = 1.6e-6), and the decision (replace machine 3) comes precisely from that failure. Do not present it as an annoyance to be fixed. Show Welch and Games–Howell, then say the conclusion about means does not change.
- **Machine 2 is "significantly different" because it was mis-set, not because it is a worse machine.** The operator knew. This is a good place for "statistical significance is not a diagnosis".
- **Throughput p = 0.0547.** NIST's text calls the difference significant. Let the reader catch it. With 3 observations per group, a 73-part difference is only borderline.
- **Pseudo-replication.** The cleanest teaching move: "average to the experimental unit, then run the one-way ANOVA". On the furnace data this reproduces NIST's F = 5.374 exactly, so no mixed-model machinery is needed. Then show the inflated 25.4 and the 64% false-positive simulation. Draw the contrast with the machine data, where sessions do not add variance (F = 0.435) and parts are fair replicates of each machine's output over those three days. Students should leave knowing that the question is "what got randomized/varied independently?", not "how many numbers do I have?".
- **The furnace zone result, stated with care.** Zones do not differ *on average* (p = 0.67), but the zone pattern changes from run to run (run × zone, p = 3e-11). For process control that means "fix run-to-run and within-run instability, not a fixed zone offset". It also explains why NIST lumps zone into "location [run]".
- **Ceramic caveats.**
  - The design is not a clean factorial at the bar level. Each lab ran only 2 of the 8 treatments, and each treatment ran in 2 labs.
  - Every (lab, bar) pair appears twice in the longitudinal subset, under different treatments. NIST does not say whether "bar" is a physical bar or a position label, so do not build a repeated-measures argument on it.
  - The interaction survives an honest check: on the 32 lab × treatment × batch means, X1 × X3 F(1, 26) = 6.85, p = 0.015. Adding `C(lab)` to the 480-row model weakens it to p = 0.051. Keep the ceramic section a "short look": the 2 × 2 table, an interaction plot, one `anova_lm` call, and one sentence on the caveat.
  - The numeric-to-code mapping for table speed and grit is not documented, and the strength unit is not stated.
- **Batch dwarfs everything in the ceramic data** (75 units vs effects of 10–30). That is the blocking lesson for free: the interaction F goes from 7.5 to 10.5 when batch is included as a block.
- **Questions an engineer would ask:**
  - Is machine 2's offset fixable by adjusting it? (Yes, per the operator.)
  - How many pins should we measure next time to detect a 0.0005 in shift? (Power exercise.)
  - Are AM parts worse? (No: time p = 0.27.)
  - Does machine 3's spread vary by day? (An exercise with Levene by day.)
  - For the furnace, how many runs versus how many wafers per zone should the next study use, given the variance components? (Most variance is between runs, so add runs, not wafers.)
- **Do not reuse the stories of other topics.** NIST Norris is 1.5's calibration dataset. Gosset/Guinness belongs to 1.3. Fisher appears only in the history box here.
- **Exercises on real data.**
  - Rerun the analysis on machine 3 alone by day (Levene).
  - The throughput power question.
  - The SiRstv certified-value check, including the float32 trap.
  - The Rothamsted oats blocking set from the first brief (`rothamsted_oats_1926.csv`) as an open exercise.
