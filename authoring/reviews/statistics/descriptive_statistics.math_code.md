# Math and code review: descriptive_statistics.ipynb

Checked against `descriptive_statistics_v2.md`, with an independent recomputation in a scratch script. The following were re-derived and are correct: the median/mean as minimizers of S1/S2, the n − 1 theorem and its proof, √(2/π) and z_0.75 (1/0.6745 = 1.4826), the 2.698σ Tukey fences, skewness and the pandas adjustment, Eq. (4), Sturges/Scott/FD, the breakdown indices (52, 130, 259) and all the Hattie Ave, Sacramento, region and Old Faithful numbers.

The truncated Appendix N values are right. The raw r-th largest values are 17.442 and 15.475, which truncate to 17.4 and 15.4. The brief's 17.44 / 15.47 are the raw values before truncation, so the notebook is correct and the brief should be updated.

EPA Eq. 10 is applied correctly (0.76 µg/m³ on 516 days). The simulation resamples real days with replacement against np.var(ref) = 11.279, which is correct. It was reproduced: the ddof=1 averages fall within 1% of σ², and the mean of s at n = 5 is 3.126.

### The 4 A/B mismatches are not all "between the exact 60.8% and the rounded 61%"
- severity: blocking
- location: cell 66
- problem: "Those 4 have |p| between 0.608 and 0.610, between the exact 60.8% and the rounded 61%." The exact value is 2s = 0.60840. EPA flagged all 4 days. Two of them have |p| = 0.60767 and 0.60837, which are below 2s, so the exact threshold would still miss them. With the threshold 2s the rule disagrees with EPA on 2 days, not 0.
- fix: Say instead: "all 4 were flagged by EPA but have |p| between 0.6077 and 0.6091, just under 0.61. EPA's cutoff was evidently a little below 61%, perhaps 2s computed on a slightly different set of days." Do not claim that the exact 2s explains all 4.

### "between 0.608 and 0.610" understates the range
- severity: nit
- location: cell 66
- problem: The minimum value is 0.6077.
- fix: Write "between 0.6077 and 0.6091".

### The regulator vs numpy gap "0.1 to 0.7" is not what the outputs show
- severity: should
- location: cell 44
- problem: The differences are 0.05 (reference 2018: 17.4 vs 17.35), 0.13, 0.72 and 0.52. "0.1 to 0.7" rounds 0.05 up. Also, "that difference decides whether it passes" overstates things. The 24-h design value is a 3-year average rounded to the nearest 1 µg/m³ (Appendix N 4.3), so a 0.05 difference rarely decides anything.
- fix: Write "from 0.05 to 0.7 µg/m³", and soften the claim to "near the standard, the choice of rule can matter".

### Claim that quantile methods differ by at most one gap is false on this data
- severity: should
- location: cell 41
- problem: "The methods differ by at most the gap between two neighbouring sorted values." The positions h differ by up to 1 between methods, so the values can span two gaps. Here lower = x_(506) = 16.433, higher = x_(507) = 16.529, and weibull = 16.545 > x_(507). The spread is 0.112, which is larger than the gap of 0.096. "consecutive days" also suggests calendar days.
- fix: Write "at most about the span of two neighbouring gaps between sorted values", and replace "consecutive days" with "neighbouring sorted values".

### Sacramento: the reason for the missing days is asserted, not shown
- severity: should
- location: cell 61
- problem: "The days around 16 November ... are not there, because the filter sampler did not run on them." The file has 1, 4, 7, 13, 22, 25 and 28 Nov, which is a 1-in-3 schedule. On that schedule 10, 16 and 19 Nov were *scheduled* days, and 21 Nov is off-schedule (probably a make-up sample). The tidy file only keeps days where both instruments have data, so a missing row can mean an invalid filter, a missing sensor day or a skipped run. The listed days (13, 21, 22, 25) do match the data. Note that the brief's "only ran on 13 and 21" is wrong and the notebook is right on that point.
- fix: Write "are not in the file: the sampler runs every third day, and the scheduled 16 and 19 November samples are missing". Do not claim a specific cause unless the raw file confirms it.

### 520 vs 517 Hattie Ave days: the explanation is incomplete
- severity: should
- location: cells 62–63
- problem: The national NC4 series has 520 days. 517 of them match the main file, and 3 days exist only in the national file. 161 of the matched days have different reference values, because they average 2 or 3 monitors. The text mentions only the averaging. The box plot labelled "Hattie Ave, NC" also gives 5 flagged days, against 8 earlier, which can confuse readers.
- fix: Add: "it has 3 extra days when only a filter sampler ran, and on 158 others (161 here) the value is an average of 2–3 monitors; that is why it flags 5 days, not 8". An alternative is to plot the 517-day `ref` for Hattie Ave.

### The log-scale histogram hides 46 values, not 42
- severity: nit
- location: cell 76, item 4
- problem: The text says "cannot show the 42 days with zero or slightly negative reference values". The bins start at 0.1, so all 46 values below 0.1 are dropped. 42 is the count of values ≤ 0.
- fix: Write "the 46 days below 0.1 µg/m³ (42 of them zero or negative)".

### The Appendix N truncation code has an unexplained guard and floors negatives
- severity: nit
- location: cell 43
- problem: In `np.floor(np.round(x * 10, 6)) / 10`, the inner `round(…, 6)` is a magic guard against floating-point error that the code does not explain. `floor` is not truncation for negative values, and the national file has negatives.
- fix: Use `np.trunc(np.round(x * 10, 6)) / 10` with the comment `# round(…, 6) avoids 17.3*10 = 172.999…`. `min(…, 8)` is redundant because ⌈366/50⌉ = 8, but it can stay to mirror the table.

### AQI shares use raw values, not truncated ones
- severity: nit
- location: cell 91
- problem: The AQI is computed on concentrations truncated to 0.1, so 9.04 counts as Good. Four values of each instrument lie in ]9.0, 9.1[. After truncation the shares are 32.9% and 68.5%, against 33.7% and 69.2%.
- fix: Add a footnote, or compare with `np.trunc(x*10)/10 > 9.0`.

### Exercise 3 crashes if done as worded
- severity: should
- location: Exercises, item 3
- problem: "repeat the simulation … drawing without replacement (`replace=False`)". `rng.choice(ref, size=(20000, m), replace=False)` draws 20000·m distinct values from 517 and raises ValueError.
- fix: Add a hint: draw each row separately (loop), or use `rng.permuted(np.tile(ref, (reps, 1)), axis=1)[:, :m]`. Also state the expected answer: E[s²] = σ²·517/516.

### Mode: the three decimals come from the file, not the instrument
- severity: nit
- location: cell 12
- problem: "The reference reports three decimals." DATA_SOURCES says values were rounded to 3 decimals when the file was built.
- fix: Write "our file stores three decimals".

### Sacramento IQR and MAD "barely change"
- severity: nit
- location: cell 59
- problem: The table shows that they do not change at all (6.100 and 3.000 in both columns).
- fix: Write "the median, the IQR and the MAD do not move at all".

### Independence of days not addressed
- severity: nit
- location: cells 26–29
- problem: "If the monitor had run on 517 other days" suggests independent days. Daily PM2.5 is autocorrelated, and the theorem's hypothesis holds only for the resampled draws.
- fix: Add one sentence noting this. It also connects to Exercise 3.

### Mixed denominators in the correction comparison
- severity: nit
- location: cells 96–97
- problem: The raw values 5.81 and 69.2% are computed on 517 days. The corrected values 0.76 and 42.4% are on 516.
- fix: Compute the raw figures on the same 516 days, or say that they differ.

### Small wording issues
- severity: nit
- location: cells 4, 19, 70, 83, Exercise 7
- problem: (a) PM2.5 is defined by *aerodynamic* diameter. (b) "9,707 days" are sensor-days. (c) The brief says Pearson's 1891 date is uncertain (1891/1892/1895), but the text states it firmly. (d) Tukey's sensitivity curve is usually scaled by (n+1); here the plain change is plotted. (e) "Percentile rank" (Exercise 7) is never defined.
- fix: (a) Say "aerodynamic diameter". (b) Write "9,707 sensor-days". (c) Write "around 1891". (d) Add "(up to a factor n+1)". (e) Define it in one line.

### BOOK_MAP story is out of date
- severity: nit
- location: scope
- problem: BOOK_MAP 1.1 still names Michelson as the main story. The notebook uses PurpleAir, which follows brief v2. The topics the map says 1.1 owns are all covered, and nothing owned by other topics is re-taught.
- fix: Update the BOOK_MAP entry to describe PurpleAir as the main thread and Michelson as the history box.

## Writer response

- A/B mismatches (blocking): fixed. The text now describes the data only: EPA flagged all 4 days, and they have |p| between 0.6077 and 0.6091, just under 0.61. The cutoff was a little below 61%, and the data do not say exactly where.
- "between 0.608 and 0.610": fixed, now "between 0.6077 and 0.6091".
- Regulator vs numpy gap: fixed. The text says "0.05 to 0.7 µg/m³" and the claim is softened to "near the standard, the choice of rule can matter".
- Quantile methods differ by at most one gap: fixed. The text now says "the span of two neighboring gaps between sorted values", and "consecutive days" became "neighboring sorted values".
- Sacramento missing days: fixed. The text names the one-in-three-day schedule and says the scheduled 10, 16 and 19 November samples are missing from the file, without giving a cause.
- 520 vs 517 Hattie Ave: fixed. The three-site comparison now uses our 517-day `ref`, so it flags 8 days, consistent with the earlier cell. The aside was removed.
- Log histogram hides 46 values: fixed. The text says 46 days below 0.1, 42 of them ≤ 0.
- Truncation code: fixed. It uses `np.trunc` with a comment explaining `round(..., 6)`. `min(..., 8)` is kept to mirror Table 1.
- AQI shares on truncated values: fixed. The cell also prints the truncated shares (32.9% and 68.5%), and the text mentions them.
- Exercise 3 crashes: fixed. Added a hint (draw rows in a loop or use `rng.permuted`) and the expected answer σ²·517/516.
- Mode decimals: fixed, now "our file stores three decimals".
- Sacramento IQR/MAD: fixed, now "do not move at all".
- Independence of days: fixed. One sentence says real days are autocorrelated and the simulation makes the draws independent on purpose.
- Mixed denominators: fixed. Raw and corrected figures are both computed on the same 516 days.
- Small wording: fixed.
  - (a) PM2.5 now says "aerodynamic diameter".
  - (b) "9,707 sensor-days".
  - (c) Pearson's date is now "around 1891".
  - (d) The sensitivity curve text adds "up to a factor n+1".
  - (e) Percentile rank is defined in Exercise 7.
- BOOK_MAP out of date: rejected for this file. The coordinator already updated the entry.
