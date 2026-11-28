# Validation: statistics / descriptive_statistics

## Checker
`check_notebook.py src/statistics/descriptive_statistics.ipynb`: **PASS** (execution, skeleton, banned patterns, 31 links, jupyter-book build). The list of links that refused automated checks is empty.

## Findings

| Finding | Review | Severity | Status |
|---|---|---|---|
| 4 A/B mismatches not explained by exact 2s | math_code | blocking | resolved |
| Regulator vs numpy gap "0.1 to 0.7" | math_code | should | resolved |
| Quantile methods differ by at most one gap | math_code | should | resolved |
| Sacramento missing days cause asserted | math_code | should | resolved |
| 520 vs 517 Hattie Ave days | math_code | should | resolved (uses 517-day ref, 8 flagged) |
| Exercise 3 crashes as worded | math_code | should | resolved |
| Math_code nits (range, 46 values, trunc, AQI truncation, mode decimals, IQR/MAD, independence, denominators, wording) | math_code | nit | resolved |
| BOOK_MAP story out of date | math_code | nit | rejected-ok (orchestrator updated it) |
| Shared-bias lesson repeated | voice | should | resolved |
| Paragraph-ending maxims | voice | should | resolved |
| "Robust" used before it is defined | voice | should | resolved |
| Negative PM2.5 contradiction | voice | should | resolved |
| Skewness denominator undefined | voice | should | resolved |
| Michelson code cell without interpretation | voice | should | resolved |
| Hattie Ave numbers change between cells | voice | should | resolved |
| Robustness defined late | voice | should | resolved |
| Sensor absent from spread theory | voice | should | resolved (prints s = 7.792) |
| Opening question not answered | voice | should | resolved (48.3% closing paragraph) |
| AI tip repeats the text | voice | should | resolved (MAD-based threshold question) |
| Voice nits (two biases, cuts, merged cells, why 1.5, fireworks, spelling, Ex 6 hint) | voice | nit | resolved |

## New problems
None blocking. Minor note: the reference "Moderate" share is 33.7% on 517 days (AQI cell) and 33.5% on 516 days (correction cell). The text says "on these 516 days", so this is consistent, though a careful reader may notice the change. Cross-references are by name only, as expected.

## Verdict
**validated**
