# Voice review: statistics / hypothesis_testing

Reviewed against `src/optimization/gradient_descent.ipynb`, `STYLE_GUIDE.md`, `CONVENTIONS.md` and the BOOK_MAP entry for 1.3. Cell locations are given by heading and by the opening words, because cell numbers move when cells are edited.

Overall: the mathematics, the stories and the failure modes are very strong. Pfizer and births are a real main thread that drives the questions, and the Wednesday-the-13th surprise is the best moment in the statistics section. It reads as a careful textbook more than as Jimmy, though. There is almost no warmth, no emoji, few invitations to the reader, and the notebook has a steady habit of quotable one-line paragraph closers, which the style guide bans. The length is mostly earned. The cuts belong in the history boxes, in the ASA recap and in two duplicated computations.

---

### Habit of aphoristic paragraph closers
- severity: blocking
- location: throughout; the clearest cases are listed
- problem: Many paragraphs end on a balanced maxim. One or two would land. Together they read as a formula:
  - "This trick of conditioning away a nuisance quantity is older than it looks." (after the scipy binomtest check)
  - "Discrete tests rarely use their full $\alpha$." (after the 154-case computation)
  - "The number of *people* in a trial is set by how many *events* it needs." (polio box)
  - "A non-significant result from a small sample is an absence of evidence." (learning bubble)
  - "That is the number a hospital manager can use to plan staffing; the p-value is not." (an "X, not Y" closer)
  - "Again the p-value adds nothing; the plot and the effect size say everything."
  - "Statistical significance is a statement about the effect *and* the amount of data together." (one hospital)
  - "...are among the cheapest ways to gain power." (Wednesday plot interpretation)
  - "A correct p-value cannot fix a wrong label." (Student box)
  - "Real, and too small to matter for staffing." (Friday questions)
  - "...and every test in this notebook needs that statement to mean what we want it to mean." (final cell)
- fix: Keep at most two, for example the hospital-manager line and the closing randomization sentence. Turn the others into plain statements, a question, or delete them. Examples:
  - tea: delete the sentence and end on "the split tells us about the vaccine."
  - 154 cases: "So with a discrete test the real size is often below the $\alpha$ we asked for, here 0.019 instead of 0.025."
  - Student box: end at "(Senn and Richardson, 1994)." and drop the moral.
  - one hospital: "...it would mean the test had little power. Try `hospital_power(300, 4000, rng)` a few times and see how often it misses."
  - cesarean by time of day: "Again the p-value adds nothing here. The plot shows the effect directly."

### Voice is correct but cold: almost no Jimmy warmth
- severity: should
- location: whole notebook
- problem: Gradient Descent has about six emoji, short exclamations ("Yay!", "A nice approach, right? 😃") and direct invitations ("We encourage you to try…"). This notebook has none of these outside the callout titles. Moments that deserve a reaction get flat sentences: the $1.4\times10^{-38}$ ("That is a number with no everyday meaning"), the Wednesday reversal ("Which one is right?"), and the dead salmon.
- fix: Add three to five light touches where the surprise is real, for example:
  - after $1.4\times10^{-38}$: "That is a tiny number 😅. For comparison, the age of the universe is about $4\times10^{17}$ seconds."
  - Wednesday: "Same 25 dates, same data, and the two tests disagree by seven orders of magnitude! 🤔 Which one is right?"
  - after the hand implementations match statsmodels: "Our hand-written Benjamini–Hochberg agrees with `statsmodels`. Nice!"

### Few in-text invitations to the reader
- severity: should
- location: main text; invitations appear only in exercises and AI tips
- problem: The reader is never told to change a number and rerun a cell, which Gradient Descent does several times.
- fix: Add one sentence in each of three places:
  - power curve: "Try moving `cutoff` from 53 to 50 and see what you trade."
  - peeking: "Change `looks` to ten equally spaced looks and see how fast the error grows."
  - skewed t-test: "Replace the exponential by `rng.lognormal` and see whether it gets worse."

### History boxes are not short
- severity: should
- location: History boxes "Mendel's peas", "the 1954 polio trial", "Student and the first paired t-test", "the dead salmon"
- problem: The brief asks for short boxes. The tea box is about right. The others are not:
  - Mendel is one long paragraph that adds Pires and Branco, the 84-df total, Fisher's quote, the assistant and Radick (2015).
  - Polio carries a second, technical paragraph on Cohen's $h$ and the arcsine transform, which is method, not history.
  - Student adds a "footnote for the careful reader" on the drug labels, plus a photo.
  - Salmon has two paragraphs, a photo and a caption that says "this is not the fish from the study".
- fix: Cap each box at about 5 to 6 sentences.
  - Mendel: end after "happens by chance only about 5% of the time", plus one sentence: "Fisher concluded the data had been adjusted; the question is still debated (see References)."
  - Polio: move the Cohen's $h$ paragraph into the main text before the cell, or into a learning bubble.
  - Student: cut the label footnote or reduce it to one clause.
  - Salmon: merge the two paragraphs and drop either the photo or its long caption.

### History-box code cells have no interpretation after them
- severity: should
- location: code cells after the tea, polio, Mendel and Student boxes
- problem: Each of these cells is interpreted *before* it runs, inside the box ("the next cell shows…"), and is followed directly by a new heading. The tea cell prints the one-mistake p-value (0.243), and the text never comments on it. The Mendel cell prints "P(fit this good or better)" with no sentence after it. The Student cell is followed directly by "## Applications and examples".
- fix: Add one sentence after each cell. Examples:
  - tea: "A single mistake gives $p = 0.24$, so with eight cups the lady has to be perfect."
  - Student: "Paired, $p = 0.003$; as two groups, $p \approx 0.08$. Same ten patients."

### "What a p-value does not tell you" is a section that summarizes the notebook
- severity: should
- location: heading "What a p-value does not tell you"
- problem: "By now we have seen p-values of $10^{-28}$ that mean something important…" introduces six ASA principles, each mapped back to an earlier example. Principles 3 to 6 restate points the notebook already made in context (Wednesday, salmon, effect size, interval). The guide bans a section that ends with a summary of itself.
- fix: Keep the opening sentence and principle 2 (p-value ≠ P(H0), with the Bayesian posterior contrast), which is new. Keep principle 1 (Mendel, model assumptions), which adds a twist. Fold the rest into one sentence with a link to the ASA statement: "The other four principles we have already met: the Wednesday 13th, the salmon, Cramér's V and the VE interval."

### AI tip on deriving the vaccine test is in the wrong place
- severity: should
- location: AI tip "derive the vaccine test, then check it", after the ASA list
- problem: It asks the reader to rederive equation (2) about 70 cells after equation (2), at the end of the applications section. Here it reads as an afterthought, but it would be useful right after "Why a coin?".
- fix: Move it right after the cell that defines `theta_of_ve` and `binom_lower_tail`, and change "push `clopper_pearson` through it" to a forward reference ("after the next subsection, …"), or keep only the first check there.

### Cramér's V used before it is defined
- severity: should
- location: "Births and the calendar", code cell with `cramers_v` and the markdown after it, "To measure the strength of the association … we used **Cramér's V**"
- problem: The cell prints Cramér's V before the reader knows what it is, and the definition arrives afterwards in the past tense.
- fix: Move the definition paragraph before the cell: "To measure *how strong* the association is we need a number that does not grow with $n$. **Cramér's V** is … Let's compute it for 2023 and 2024."

### Undefined or dropped-in terms
- severity: should
- location: several
- problem:
  - $z_\alpha$ and $z_\beta$ in equation (4) are never defined as upper quantiles.
  - "interim success required a higher posterior probability than the final analysis" uses Bayesian vocabulary before Bayesian Analysis and without explanation.
  - "the exact power uses the noncentral t-distribution" names a distribution the reader has not met.
  - "Poisson-like" in the $E_i$ note is vague.
- fix: Make four small changes:
  - eq (4): "where $z_\alpha$ is the upper-$\alpha$ quantile of $N(0,1)$, `stats.norm.ppf(1 - alpha)`".
  - success boundaries: drop the posterior parenthetical, or say "(the protocol states its rule in Bayesian terms; we use the equivalent case counts)".
  - noncentral t: "(the distribution of $t$ when $H_0$ is false; `statsmodels` handles it for us)".
  - $E_i$ note: "approximately Poisson".

### Duplicate computations that can go
- severity: should
- location: (a) "Counting in categories", the Pfizer 2×2 chi-square cell with z-test, Yates and Fisher; (b) "Sensitivity analysis", the cell "for ve1 in [0.7, 0.6, 0.5, 0.45, 0.4]"
- problem:
  - (a) Running chi-square, z, Yates and Fisher on Pfizer gives four more p-values of about $10^{-38}$. The cell's third comment then admits it answers the wrong question (VE = 0, two-sided). The $X^2 = Z^2$ point was already derived.
  - (b) The VE-shrink cell repeats what exercise 5 asks for and what equation (4) already says.
- fix:
  - (a) Keep the cell but cut comments 2 and 3 to one line each, or move the Fisher-vs-binomial comparison into exercise 4.
  - (b) Cut cell (b) and its two paragraphs, and point to exercise 5 instead. This also makes the sensitivity section focus on the one sweep the BOOK_MAP asks for.

### Length: mostly earned
- severity: nit
- location: whole notebook (109 cells)
- problem: The notebook covers everything BOOK_MAP 1.3 owns, with two threads, and the long parts (power and sample size, peeking, Friday the 13th) are the best parts. The excess is in the places above: the history boxes, the ASA recap, the two duplicate cells and the misplaced AI tip.
- fix: Apply the cuts above, about 6 to 8 cells and much prose. Do not cut the peeking simulation, the Wednesday reversal or the skewed t-test failure.

### Opening paragraph 3 is generic
- severity: nit
- location: intro, "**Hypothesis testing** is that rule, made precise…"
- problem: "The idea is simple. The details (what "surprising" means, …) are where people get into trouble, and they are what this notebook is about." The parenthetical list is a table of contents, and "where people get into trouble" is filler.
- fix: "**Hypothesis testing** is that rule, made precise: assume nothing is going on, compute how surprising the data would be, and reject the assumption when they are too surprising. Simple to say. But how surprising is too surprising, how often will we be wrong, and how much data do we need? 🤔"

### Opening roadmap paragraph is long
- severity: nit
- location: intro, "We follow two real threads…"
- problem: One 4-sentence paragraph lists both threads, the logic of huge $n$, the paired-design payoff and all five history boxes.
- fix: Split it into two short paragraphs, one per thread, and drop the list of history boxes. Readers will meet them.

### Ending on 1954 data instead of the main thread
- severity: nit
- location: last subsection "When the assumptions fail", "Comparable groups"
- problem: The notebook does end on real data, but on the 1954 polio refusers, which was supposed to be a history box. The main thread (Pfizer, births) is not the last thing the reader sees.
- fix: Either add one closing sentence tying back to Pfizer ("this is exactly why C4591001 randomized volunteers instead of comparing them with the unvaccinated public"), or swap the order so that "Independence" (Pfizer households) comes last.

### "Some comments:" after a table is fine; one bulleted engineer list is fine
- severity: nit
- location: "Two ways to be wrong", "Some questions an engineer would ask"
- problem: None. Both follow the house style. Noted so they are not "fixed" by mistake.
- fix: Keep.

### Strengths to keep
- severity: nit
- location: n/a
- problem: n/a. These are the best parts of the notebook:
  - "Nature does not know what day it is, but hospitals do."
  - the Wednesday two-sample vs paired reversal
  - the peeking simulation showing 1.8% → 5.6%
  - the AI tip on peeking, which names the wrong $1-0.975^5$ answer and gives a code check
  - the honest notes on the dropped 32-case look and on the WONDER weekend definition
- fix: Keep as is.

## Writer response

- Aphoristic closers (blocking): fixed. I rewrote or deleted all the listed ones except two: the hospital-manager line and the closing randomization sentence, which now ties back to the Pfizer trial.
- Warmth: fixed. Added emoji or exclamations at four surprises: the 1.4e-38 result, the peeking result (now "more than triples, 1.9% to 5.6%"), the Wednesday reversal, and "Nice!" after BH matches statsmodels. The intro now ends on a question.
- Invitations: fixed. There are now four "try" sentences: change the cutoff, change the looks, run `hospital_power(300, ...)`, and use a lognormal in the skewed t-test.
- History boxes: fixed. Moved the Cohen's h paragraph into the main text before the polio cell. Trimmed the Mendel, Student and salmon boxes. The salmon box is one paragraph with a short caption.
- Interpretation after the history-box cells: fixed for tea, polio, Mendel and Student.
- ASA section: fixed. It keeps the opening, principles 1 and 2, and one sentence for the other four, with a link to the statement.
- Misplaced AI tip: fixed. It now sits right after equation (2), with a forward reference for the interval check.
- Cramér's V order: fixed. The definition now comes before the cell.
- Undefined terms: fixed. Defined $z_\alpha$, replaced the posterior parenthetical with "the protocol states its rule in Bayesian terms; we use the equivalent case counts", glossed the noncentral t, and changed "Poisson-like" to "approximately Poisson".
- Duplicates: (a) I trimmed comments 2 and 3 to one line each. (b) I cut the VE-shrink cell and moved it into exercise 5.
- Nits: fixed the intro paragraph 3 and split the roadmap paragraph. The ending now ties back to Pfizer's randomization.
