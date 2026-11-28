# Validation: `src/statistics/anova.ipynb`

## Checker

`check_notebook.py`: **PASS** (execution, skeleton, banned patterns, 27 links, jupyter-book build).

Links that refused automated checks: the two Penn State STAT 502 pages (Lesson02, Lesson05), "certificate not verifiable by requests; status 200". Both are legitimate pages on online.stat.psu.edu. Fine.

## Findings

| Finding | Source | Severity | Status |
|---|---|---|---|
| NIST's 30.0094 comes from single precision | math_code | should | resolved (float32 cell gives 30.0094, cell 28) |
| Post-hoc power from observed effects is circular | math_code | should | resolved (cell 53 caveat, reframed as planning) |
| "Real but more modest" at p = 0.051 | math_code | should | resolved (cells 73–74, "at the edge of the 5% level") |
| AI tip check (a) fails with `two_way_anova` | math_code | should | resolved (cell 65) |
| Exercise 8 with 1 wafer per zone | math_code | should | resolved (2, 4, 8 wafers; asks why 1 is impossible) |
| DATA_SOURCES.md lacks the NIST files | math_code | should | rejected-ok (orchestrator owns the file) |
| Math/code nits (8) | math_code | nit | resolved |
| AI tip check (a) returns NaN | voice | blocking | resolved (cell 65) |
| Answer to the opening question in a callout | voice | should | resolved (cell 43, main text) |
| Story told twice at the start | voice | should | resolved (cell 3) |
| Aphoristic closers | voice | should | resolved (two kept deliberately, acceptable) |
| Theorem proof wall of text / number clash | voice | should | resolved (named list, cell 18) |
| No intuition for MSB under H0 | voice | should | resolved ("wobble" paragraph, cell 17) |
| AI tip 1 check does not test the prompt | voice | should | resolved (cell 23; 1.85 + 60 and 177/175 are correct) |
| "8 labs" from nowhere, missed pseudo-replication link | voice | should | resolved (cells 66, 72–74) |
| "Disagree only mildly" | voice | should | resolved (cell 62 onward) |
| Two-factor theory loses the factory | voice | should | resolved (cell 47) |
| Cadence | voice | should | resolved (paragraphs split, reactions and invitations added) |
| History box long | voice | should | resolved (three sentences, cell 54) |
| Voice nits (15) | voice | nit | resolved, except "Here is" in cell 33, kept with a sound reason |

## Spot checks

The numbers in the text match the outputs: 13%, F = 30.01 / 30.0094, 1.36, the Tukey HSD 0.586, Welch 51.34, Games–Howell p = 0.007, throughput p = 0.0547, power 0.57/0.90, the Tukey throughput p = 0.048 (recomputed), furnace F 9.78 / 5.374 / 25.4 / 0.52 / 2.52, false alarm rates 0.635 / 0.051, ceramic F values, batch means 689.0 / 611.2 (recomputed), and interaction p = 0.0509.

## New problems (minor, not blocking)

- Equation numbering is out of order. The decomposition is tagged (10) in cell 47, but (9) is defined later, in cell 51. Renumbering to (9)/(10) in reading order would read better (the `two_way_anova` docstring and cell 60 cite (10)).
- Cell 10 still says "Then, if this test rejects, we look for the pairs ...", which mildly conflicts with cell 53's point that Tukey needs no preliminary F test. A small rewording would make them consistent.

## Verdict

**validated**
