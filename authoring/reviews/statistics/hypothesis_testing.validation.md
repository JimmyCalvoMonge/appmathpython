# Validation: statistics / hypothesis_testing

## Checker

`check_notebook.py src/statistics/hypothesis_testing.ipynb`: **PASS** (execution, skeleton, banned patterns, 31 links, jupyter-book build).

Links that refused automated checks (403): doi.org/10.1056/NEJMoa2034577 (Polack et al. 2020), doi.org/10.1080/00031305.2016.1154108 (Wasserstein and Lazar 2016), wonder.cdc.gov/natality-expanded-current.html, www.cdc.gov/nchs/fastats/delivery.htm. All four are the correct DOIs and real CDC pages on sites that block bots. They are legitimate.

## Findings

| Finding | Severity | Status |
|---|---|---|
| Two-sample sample-size inflation factor is wrong | blocking | resolved (new cell computes 9.5 from 580 and 585) |
| Protocol's 0.021 / 0.866 reproduced by the full design | should | resolved (parenthesis removed; cell after the sequential simulation states the match) |
| "This is why the protocol needed 164 instead of 154" | should | **open** (fixed in the multiple-testing cell, but the intro still says the power calculation "explains why it needed 164 cases") |
| Exercise 8 asks to verify a bound that holds with equality | should | resolved |
| Mendel 84-df probability | should | resolved (0.99993 via Pires and Branco, modern 0.99997) |
| Fisher two-sided vs one-sided binomial | should | resolved (`alternative="less"`, 1.3e-38) |
| Muddled sentence on p-value uniformity | should | resolved |
| Interval "compatible with nothing outside" | nit | resolved |
| X^2 = Z^2 "as in the derivation above" | nit | resolved |
| Tail exponent rounding | nit | rejected-ok (order of magnitude) |
| Global `looks` in simulation helpers | nit | resolved |
| Loop instead of vectorised t-test | nit | resolved |
| Missing axis label | nit | resolved |
| Peeking bounds in AI tip | nit | resolved |
| Aphoristic paragraph closers | blocking | resolved (listed ones rewritten; hospital-manager line kept) |
| Voice cold, no warmth | should | resolved |
| Few in-text invitations | should | resolved (four "try" sentences) |
| History boxes too long | should | resolved |
| No interpretation after history-box cells | should | resolved |
| ASA section summarizes the notebook | should | resolved |
| AI tip on deriving the test misplaced | should | resolved |
| Cramér's V used before defined | should | resolved |
| Undefined terms (z_alpha, posterior, noncentral t, Poisson-like) | should | resolved |
| Duplicate computations | should | resolved |
| Length | nit | resolved |
| Intro paragraph 3 generic | nit | resolved |
| Roadmap paragraph long | nit | resolved |
| Ending on 1954 data | nit | resolved (closing ties back to C4591001) |

## New problems

1. **Repetition in the closing cell (should).** "Comparable groups" interpretation: "This is why both the 1954 and the 2020 trials randomized volunteers to vaccine or placebo: ..." is followed by "And it is exactly why C4591001 randomized its 43,548 volunteers instead of comparing ...". The two sentences make the same point; the second was added by the ending fix. Merge them into one.
2. **Intro contradicts the power section (should; same as the open math finding).** Intro: "redo the power calculation of its protocol, which explains why it needed 164 cases and about 44,000 people." The notebook shows 154 cases suffice for a single look and that the full design at 164 has power 0.866, so it does not explain the 164. Suggest "and see how close our calculation comes to its 164 cases and about 44,000 people".
3. **Repetition in the Wednesday cell (nit).** "The paired test, on the *same 25 dates*, says ... Same 25 dates, same data, and the two tests disagree ..." Drop one "same 25 dates".
4. **Double lead-in (nit).** After the VE = 30% paragraph: "Let's name the pieces we just used." immediately followed by "Some comments:". Keep one.

All printed numbers checked against the text (1.4e-38, 7.6e-28, 90.0-97.9%, 0.012/0.874, 153/154/164, 150 vs 154, 1.9% to 5.6%, 0.021/0.866, BH 55 of 100 and 0.08, X^2 131,891, Mendel 0.048, Student 0.0028/0.079, Cramér's V 0.091/0.195, hospital power, Friday/Wednesday t-tests, 9.5 factor, skewed t-test errors, polio 13.3): all match.

## Verdict

**not validated**: the checker passes and no blocking finding is open, but one should finding (the 164-case claim, still in the intro) and one new should-level repetition remain.

## Orchestrator check

Both open should items and both nits confirmed fixed in the notebook. Verdict: validated.
