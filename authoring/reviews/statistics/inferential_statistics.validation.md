# Validation: Inferential Statistics

## Checker
`check_notebook.py src/statistics/inferential_statistics.ipynb`: RESULT: PASS (execution, skeleton, banned patterns, 24 links, jupyter-book build all ok). The "links that refused automated checks" list is empty. Nothing to judge by hand.

## Findings (blocking and should)

| Finding | Source | Severity | Status |
|---|---|---|---|
| "Down to 4.6%" for 30 df is wrong | math_code | blocking | resolved (cell 51: 4.2%, matches 2.0423/1.96) |
| "NHANES design effect of 3.69, isolated" overstates the link | math_code | should | resolved (cell 103) |
| "Correct for every sample size" needs normality | math_code | should | resolved (cell 91) |
| Exercise 8 promises a CDC comparison for SBP | math_code | should | resolved (exercise 8) |
| Habit of aphoristic closers | voice | should | resolved (two kept on purpose) |
| Opening examples that never come back | voice | should | resolved (cell 0, ceramic only) |
| Measurement-error assumption too early; theta means two things | voice | should | resolved (cells 3, 106) |
| "First kind / second kind" point the wrong way | voice | should | resolved (cell 87: allowables use tolerance limits, the second kind in the quote) |
| Why divide by n-1? | voice | should | resolved (cell 27) |
| t-distribution cell carries too much | voice | should | resolved (split, chi-square check 3.004 added) |
| NHANES box: generic list and history quote | voice | should | resolved; suggested uses not adopted because unsourced in brief: rejected-ok for that part |
| Taylor linearization jump | voice | should | resolved (cells 67-68) |
| Gosset replay repeats theory and breaks flow | voice | should | resolved (moved to "How close to 95% should one run be?") |
| 600 MPa needs a consequence; shorter disclaimers | voice | should | resolved (cell 74) |
| Acceptance AI tip gives away the answer | voice | should | resolved (cell 80) |
| Clustering section misses the ceramic labs | voice | should | resolved (cells 103-105) |
| Last paragraph restates nonresponse caution | voice | should | resolved (cells 70, 110) |

All nits were also addressed per the writer responses; spot checks (f-string labels, lower_bound on last axis, excess kurtosis 2.09 printed and cited as 2.1, 8.3% below 600 printed, Neyman title in full) confirm.

## New problems
Numbers in the text checked against outputs: 94.8%, 83.6%, 0.143, 94.5%, 3.182/62%, 174.97/175.07, 46.6%/29.4%, 0.287/0.214, 3.69/3.01, 730, 617.06/563.04/629.53/577.90, acceptance 77%/94%/7%/12%/24%, 89-91% vs 97%, 70%/91.8%/94.0%, 95.2/95.0 and 85.7/85.5, sd 0.82% (1.3 sd for 93.9%), SBP 4.7/1.1 and 3.6/1.8, rho 0.03 / 1.1, clustered 95.6/90.8/74.8, bias 92.6%, -0.60 cm / 4.0 SE. All match. Equation references (1)-(6) resolve. No repeated text found.

Cosmetic only (not blocking):
- Cell 70: "We got the CDC's numbers! 🤗 a weighted mean ..." the sentence after the emoji starts lowercase.
- Cell 67: "(We will estimate the second one with the naive s/sqrt(n) ...)": "the second one" (the SRS variance) is a bit vague.

## Verdict
validated
