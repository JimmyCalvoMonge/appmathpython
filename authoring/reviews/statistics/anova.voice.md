# Voice review: Analysis of Variance

Cell numbers are 0-indexed, counting every cell (markdown and code) from the title cell. For reference: cell 3 is "### Three machines, one replacement", cell 17 is "### The model and the F statistic", cell 37 is "### Assumptions and residual checks", cell 45 is "### Two factors and interaction", cell 48 is "## Applications and examples", cell 53 is the oxide furnace, cell 65 is the ceramic bars, cell 72 is "## Sensitivity analysis", cell 75 is "## Exercises".

Overall: the factory thread works. The screw-machine study drives the first half question by question: "which one should go?", why not pairwise t-tests, what about the spread, does the broken assumption change anything, and are 60 pins really 60 replicates? The reveal that machine 2, the "most significant" one, only needed adjusting is a good payoff. The pseudo-replication lesson lands. Naive versus averaged F, the variance formula, the wrong denominator for zones, the simulation where the wrong test rejects 63.5% of the time against 5.1% for the right one, and the callback to the pin sessions ("the same check, done one level down, gives opposite answers") make it the strongest stretch of the statistics section so far. Most findings below are about cadence. The text is denser and more formal than Jimmy's: long derivation paragraphs, a single emoji, and a habit of moral-of-the-story closers. There is also one AI-tip check that breaks with the notebook's own function, an undefined "8 labs" in the ceramic caveat, and the main story's resolution sitting inside a callout.

---

### AI tip check (a) returns NaN with the notebook's own function
- severity: blocking
- location: cell 64, "🤖 AI tip", **How to check it**
- problem: "(a) average the two wafers and run `two_way_anova` on the 84 zone averages; with one value per cell the residual *is* the run $\times$ zone term, and the zone $F$ must equal $0.52$." With one observation per cell, `two_way_anova` gives the `Residual` row 0 sum of squares on `N - n_a * n_b = 0` degrees of freedom. Its mean square is 0/0 = NaN, so every $F$ in the table is NaN. A reader who follows the instruction gets NaN instead of 0.52 and cannot tell whether the assistant or the notebook is wrong. That defeats the purpose of a verification tip.
- fix: "**How to check it:** (a) Average the two wafers (`zone_avg` from above) and fit the additive model `smf.ols("thickness_angstrom ~ C(run) + C(zone)", data=zone_avg)`. With one value per cell, the residual of this model *is* the run $\times$ zone interaction, so `anova_lm` must give the zone $F = 0.52$. You can also read it off our `furnace_table`: `ms_f["zone"] / ms_f["run x zone"]`. (b) Plug the assistant's denominator into the simulation above: a correct choice rejects about 5% of the time when there is no zone effect."

### The answer to the opening question is in a callout box
- severity: should
- location: cell 41, "🌍 Real world: what the shop decided"
- problem: The notebook opens with "Which one should go?" and the answer ("The team recommended replacing machine 3. Machine 2 [...] only needed adjusting.") arrives in a side box that a reader may skip. The style guide makes the recent industrial case the main thread and keeps callouts for side material. This is the climax of the main thread. The operator who "*knew* that machine 2 was not set correctly" but left it alone because of the study is also the best human moment in the notebook.
- fix: Move it into the main text, right after the Welch/Games–Howell result, in Jimmy's voice: "So, which machine goes? NIST's conclusions read like a detective story. Machines 1 and 2 had about the same spread but clearly different locations. When the team asked the operator, he said he *knew* machine 2 was not set correctly, but he had not touched it because he knew a study was going on and did not want to spoil the results! 😅 Machine 3 scattered more, produced fewer parts (we check that claim below), and had to be taken down several times for minor repairs. The recommendation: replace machine 3, and just adjust machine 2. The machine with the most 'significant' difference in means was the easiest one to fix." Keep the callout format for the Fisher history box only.

### The story is told twice at the start
- severity: should
- location: cell 0, first paragraph, and cell 3, first paragraph
- problem: Cell 0: "A machine shop has three automatic screw machines and money to replace one of them. Which one should go? The quality engineers pull samples [...]". Cell 3: "Here is the story, as NIST tells it [...]. A machine shop has three automatic screw machines that produce various parts, and the capital to replace one of them. The quality-control department was asked to recommend which one." The second version restates the first almost word for word.
- fix: Start cell 3 with what is new: "NIST's Machine Screw Case Study gives the details. The part was a steel pin with a diameter of $0.125 \pm 0.003$ inch [...]". Drop the repeated sentence about the shop and the capital.

### Habit of aphoristic closers
- severity: should
- location: cells 36, 39, 50, 52, 61, 63, 71, 74
- problem: The style guide allows one or two quotable one-liners per notebook. This one ends paragraph after paragraph on a moral:
  - cell 36: "\"significantly different\" says *that* the machines differ, and says nothing about *why*."
  - cell 39: "First, notice that here the failure *is* the finding."
  - cell 50: "It is a good habit to read the p-value yourself and not only the sentence around it."
  - cell 52: "That is one more reason to report effect sizes and intervals along with the p-values."
  - cell 61: "[...] measured by the run $\times$ zone mean square, and not the tiny difference between two neighbouring wafers." and "[...] and no fixed zone offset would remove it."
  - cell 63: three in a row: "**the $F$ test is only as good as the independence of the replicates it is given**", "The question to ask of any dataset is \"what was randomized or varied independently?\", before \"how many numbers do I have?\"", "and only the data can tell you which case you are in."
  - cell 71: "let the block absorb the variation you are not interested in."
  - cell 74: "(it buys protection for free)".
- fix: Keep two: cell 39 ("here the failure *is* the finding", which is earned and specific to the story) and one line in cell 63. In cell 63, drop the bold maxim and the last clause and end on content: "This is the failure to remember. The pseudo-replicated test is not slightly off; it is wrong two times out of three, and more wafers per zone do not help (try it in the exercises). Before counting how many numbers you have, ask what was varied independently: here, runs and zones within runs, not wafers." In cell 36, end at "[...] the machine the shop decided to keep. To understand why, we need to look beyond the means." and drop the that/why line. In cell 50, end at "[...] the number in its own table does not quite do that." The surprise speaks for itself. In cell 52, cut the last sentence or replace it with the concrete explanation suggested below.

### Theorem proof: item numbers clash with equation numbers, and it is one wall of text
- severity: should
- location: cell 18, paragraph starting "Here is why, for the balanced case"
- problem: The proof labels its steps "(1)", "(2)", "(3)" and then says "Dividing (3) by (1), each over its degrees of freedom". The notebook already has equations (1), (3) and (4) a few lines above, and equation (3) is $\mathbb{E}[SSW]$. A reader will look up the wrong thing. It is also a single paragraph of about 130 words with three arguments packed in, where the style guide asks for 2 to 5 sentences per paragraph.
- fix: Make it a numbered list that mirrors the theorem, and refer to the items by name: "Here is why, in the balanced case $n_1 = \cdots = n_k = n$ (the pins have $n = 60$), using only the facts in the bubble:\n1. *SSW.* Each group is a normal sample, so $(n-1)s_i^2/\sigma^2 \sim \chi^2_{n-1}$. The groups are independent, so $SSW/\sigma^2$ is a sum of $k$ independent $\chi^2_{n-1}$, that is $\chi^2_{N-k}$.\n2. *Independence.* $SSB$ only uses the group means and $SSW$ only the group variances, and in a normal sample the mean is independent of the variance.\n3. *SSB under $H_0$.* The $k$ group means are then a normal sample with mean $\mu$ and variance $\sigma^2/n$, so $\sum_i(\bar y_i - \bar y)^2/(\sigma^2/n) = SSB/\sigma^2 \sim \chi^2_{k-1}$.\n\nPutting item 3 over item 1, each divided by its degrees of freedom, gives exactly the $F$-distribution of the bubble."

### No intuition for why MSB estimates σ² under H0
- severity: should
- location: cell 17, between "What do they estimate?" and equation (4)
- problem: $\mathbb{E}[MSW] = \sigma^2$ gets a one-line reason, but for $MSB$ the reader goes straight into an expansion with $\bar\varepsilon_i$, $\bar\varepsilon$ and a compressed step ("expand the square and use $\sum_i n_i \bar\varepsilon_i = N\bar\varepsilon$ to get [...]"). A first-time reader can follow the algebra line by line and still not see *why* the group means, which are averages, should estimate the variance of a single pin. That idea is the heart of ANOVA.
- fix: Add two sentences before the algebra: "Here is the intuition. Even when the machines are identical, each machine's average wobbles from sample to sample, with variance $\sigma^2/n$ (the standard error from *Inferential Statistics*). $SSB$ measures that wobble and multiplies it by $n$, so with no real differences it estimates $n \cdot \sigma^2/n = \sigma^2$, the same number as $MSW$. Real differences between machines add to the wobble. Let's check that the algebra agrees."

### AI tip 1 check does not test what the prompt asks
- severity: should
- location: cell 23, "🤖 AI tip", **How to check it**
- problem: The prompt asks for the derivation of $\mathbb{E}[MS_{\text{between}}]$ and $\mathbb{E}[MS_{\text{within}}]$, and "What to look for" is about equation (4). The check is a permutation test, which only checks the null distribution of $F$. It never checks the expected mean squares the assistant was asked to derive. It also introduces a new concept (**permutation test**, in bold) inside a callout, and ends with a forward reference ("the real $F$ we compute next").
- fix: Give the check two parts, the first tied to the derivation: "**How to check it:** (a) Expectations: simulate three machines with effects $\tau = (-1, 0, 1)$ mils, $n = 60$ and $\sigma = 1.36$, average $MSB$ and $MSW$ over a few thousand runs, and compare with equations (3) and (4): you should get about $1.85$ and $1.85 + 60$. (b) Distribution without normality: shuffle the `machine` column of `pins` with `rng.permutation`, recompute $F$ with `stats.f_oneway` 10,000 times, and overlay the histogram on `stats.f.pdf(x, 2, 177)`." Keep the permutation idea, but describe it in one plain sentence ("shuffling the labels destroys any real machine effect") rather than as a bolded new term.

### "8 labs" and "8 treatments" appear from nowhere, and the pseudo-replication link is missed
- severity: should
- location: cell 71, second paragraph; cell 65
- problem: "the design is not a clean factorial at the level of the bars, because each of the 8 labs ran only 2 of the 8 treatments. If we also add the lab as a block [...] $p = 0.051$". Labs were never mentioned in the description of the study (cell 65), and "8 treatments" relies on the down feed rate, which was named once and then dropped. The $p = 0.051$ is stated without code. More importantly, this is the furnace lesson again: the 15 bars of one lab and treatment are like the two wafers of one zone, subsamples of one experimental unit. The notebook does not say so. That is the best chance to show the reader that pseudo-replication is not a furnace curiosity.
- fix: In cell 65, add: "The bars were ground in 8 labs of the consortium, and each lab ran 2 of the $2^3 = 8$ combinations of the three settings, 15 bars each." In cell 71: "Does this remind you of the furnace? The 15 bars that one lab ground with one setting share the lab, the machine and the day. They look a lot like the two wafers of a zone: several measurements of one experimental unit. If we add the lab as a block, the interaction weakens to $p = 0.051$ (one line of code: add `C(lab)` to the formula, try it). The evidence is real, but more modest than the bar-level tables suggest. Exercise 10 asks you to average down to the lab, as we did with the wafers."

### "Disagree only mildly" contradicts what was just shown
- severity: should
- location: cell 61, "#### How often does pseudo-replication fool us?"
- problem: "On these data the two tests happen to disagree only mildly." A few lines above the notebook has $p = 0.67$ against $p = 0.064$ and a "hurried engineer" ready to adjust the zone offsets. A reader will not call that mild. The intended point (neither rejects at 5%) is lost.
- fix: "On these data neither test crosses the 5% line, so the damage looks limited: a p-value of 0.064 instead of 0.67. Is that luck? Let's ask the engineer's question: if the zones were truly *identical*, how often would each test claim they differ?"

### The two-factor theory loses the factory
- severity: should
- location: cell 45, "### Two factors and interaction"
- problem: This is the only theory section that opens on a generic sentence ("Often an experiment varies two things at once: a speed *and* a tool, a temperature *and* a time.") and then goes straight to a model with sum-to-zero constraints. The pin data already contain a natural second factor that NIST cared about: they sampled morning and afternoon "because machines sometimes behave worse right after they are started" (cell 3). There is also a notation clash: $\alpha_i$ is the main effect of $A$ here and the significance level everywhere else in the notebook.
- fix: Open with the shop's question: "Remember why NIST sampled in the morning and the afternoon separately: machines sometimes behave worse right after they are started. So the engineer could ask two things at once: do the machines differ, and does the time of day matter? And a third, subtler one: is there a machine that is worse *only* in the morning? That last question is an *interaction*." Then give the model. Rename the main effects (for example $a_i$, $b_j$, $(ab)_{ij}$) or say once that this $\alpha_i$ is not the significance level. Exercise 6 already uses this data, so the section and the exercise would connect.

### Cadence: denser and more formal than the reference
- severity: should
- location: whole notebook; worst in cells 14, 17, 18, 59, 61
- problem: The reasoning is excellent, but long stretches read like a careful textbook and less like Jimmy at the board. Several paragraphs run 6 to 9 sentences (cell 14's derivation paragraph, cell 18's proof, cell 59's "There is an even worse version" parenthetical, cell 61's bubble). The notebook has one emoji ("Yay! 😃" in cell 22), where Gradient Descent has about six. Outside the exercises there are only two in-text invitations ("try `stats.tukey_hsd(*tp_groups)`", "try it in the exercises"). Jimmy's small reactions ("A nice approach, right?", "*Note: what is this?!*") show up only once, in "*Note: why should squares add up?*", which works well.
- fix: Split the long paragraphs (see the theorem finding). Add two or three moments of reaction where the story earns them: after the 13% false-alarm result in cell 10 ("13% instead of 5%, and we only have three machines! 😬"), after the 63.5% in cell 63, and after the operator reveal. Add an invitation in the pins section, e.g. after cell 36: "Try changing `alpha` in `tukey_by_hand` to 0.01. Does any pair stop being significant?"

### History box is long
- severity: should
- location: cell 47, "🌍 Real world: where ANOVA and the letter F came from"
- problem: The style guide asks for *short* history boxes. This one has nine sentences of dates and names (1890–1962, 1919 to 1933, 1843, 1918, 1923, 1922, 1925, 1934, 1949), and it sits between the two-way function and the applications, where it interrupts more than it explains. Its best sentence is the last one, which ties Fisher's nested potato trial to the furnace.
- fix: Cut it to four sentences and move it just before the furnace study, where its last sentence pays off: "ANOVA was born in a field. At the Rothamsted Experimental Station in England, Ronald A. Fisher and Winifred Mackenzie published the first ANOVA table in 1923, for a potato trial, and the letter $F$ was given in Fisher's honor by George Snedecor in 1934. That potato trial had patches nested inside varieties. So Fisher already faced the question the furnace is about to raise: which mean square is the right yardstick?"

### Run comparison: the lesson rests on "eleven orders of magnitude"
- severity: nit
- location: cell 59, first paragraph
- problem: "The runs still differ ($p \approx 1.4 \times 10^{-7}$), but the evidence is about eleven orders of magnitude weaker than the naive analysis claimed." Both analyses reject, and comparing $10^{-18}$ with $10^{-7}$ means little to an engineer. The reader may conclude that pseudo-replication does not matter in practice. The parenthetical "$F = 25.4$" also quotes a number that only appears in the next table.
- fix: "The runs still differ, so here the mistake does not change the decision. It only inflates $F$ from 5.4 to 9.8. Keep that in mind: with the zones, where the effect is small, it will. (An even worse version, also common, divides the run mean square by the wafer-to-wafer mean square. You will see it in the `run` row of the next table: $F = 25.4$.)"

### Why would the engineer care whether runs differ?
- severity: nit
- location: cell 55, "#### Do the runs differ?"
- problem: The question about runs is asked without saying what a yes would mean for the process.
- fix: "Do the runs differ? If they do, the furnace does not repeat itself from one load to the next, and that run-to-run drift is what a control chart would have to watch."

### Tukey and F disagree, but the reason is left vague
- severity: nit
- location: cell 52, last sentences
- problem: "The two procedures ask slightly different questions, and near the threshold they can disagree." The reader is not told what the different questions are, and this contradicts the workflow set up in cell 10 (ANOVA first, then Tukey).
- fix: "The $F$ test spreads its attention over every way the three means could differ (that is its 2 degrees of freedom), while Tukey looks straight at the largest gap, between machines 2 and 3. When one pair carries all the difference, Tukey can see it a little sooner."

### σ = 1.36 is used before it is derived
- severity: nit
- location: cell 21, `rng.normal(124, 1.36, ...)`
- problem: The value 1.36 is explained only in cell 26 ("$\sqrt{1.8453} = 1.36$ mils").
- fix: In cell 20, add: "We use a pin-to-pin standard deviation of 1.36 mils, which is what the pins themselves will give us in a moment."

### "Pythagoras' theorem in ℝᴺ" is dropped without support
- severity: nit
- location: cell 14, end of the derivation paragraph
- problem: "Geometrically, the vector of within-group deviations is orthogonal to the vector of between-group deviations, and equation (1) is Pythagoras' theorem in $\mathbb{R}^N$." For a reader meeting ANOVA for the first time, this is a new idea in half a sentence, at the end of an already long paragraph.
- fix: Make it its own short *Note:*: "*Note:* the vanishing cross term says that the vector of $N$ within-group deviations and the vector of $N$ between-group deviations are perpendicular. So equation (1) is Pythagoras' theorem, $c^2 = a^2 + b^2$, in $N$ dimensions."

### Bold used for emphasis
- severity: nit
- location: cells 3, 10, 53, 55, 62, 63, 72
- problem: The style guide reserves bold for terms being defined. Here bold is also used for emphasis: "**10 parts, twice a day (morning and afternoon), for three days, from each of the three machines**", "**one single test**", "**21 runs**", "**2 wafers were measured from each of the 4 zones**", "**no zone effect at all**", the cell 63 maxim, "**equal means**".
- fix: Use italics or plain text for these. Keep bold for **ANOVA**, **mean squares**, **F statistic**, **experimental unit**, **pseudo-replication**, and the other defined terms.

### Bullet list with bold labels
- severity: nit
- location: cell 39, "Two standard tools drop it:"
- problem: Two bullets that begin with bold labels (**Welch's ANOVA**, **Games–Howell**), a pattern on the style guide's list. Two items read better as prose.
- fix: "Two standard tools drop it. **Welch's ANOVA**, `stats.f_oneway(..., equal_var=False)`, does not pool the variances, just like Welch's $t$-test. The **Games–Howell** procedure, `stats.tukey_hsd(..., equal_var=False)`, does the same for Tukey's pairwise comparisons."

### "Here is ..." tic
- severity: nit
- location: cells 3, 11, 18, 31
- problem: "Here is the story", "Here is the central idea, and an engineer will recognize it at once", "Here is why", "Here is the reason for the `ols` above". Four section openers with the same formula, and "an engineer will recognize it at once" is generic.
- fix: Vary them, or replace them with the question they answer: cell 31, "Why did statsmodels call a *regression* to give us an ANOVA table?"; cell 11, "How do we decide whether a gap between means is big? Think of a radio receiver."

### Code cells 5 and 6 have no set-up sentence
- severity: nit
- location: cells 4 to 6
- problem: Three code cells in a row (imports, loading, boxplot) with no sentence between them. The printed group table in cell 5 is only interpreted after the plot.
- fix: End cell 3 with "Let's load the 180 diameters and look at them, machine by machine." The interpretation in cell 7 can then cover both outputs.

### Unexplained constant in the expected-mean-squares bubble
- severity: nit
- location: cell 61, "🧠 Learning bubble: expected mean squares"
- problem: The coefficient $\frac{42}{3}$ and the "2" in front of $\sigma^2_{\text{rz}}$ are not explained.
- fix: Add: "(42 is the number of wafers per zone, 21 runs × 2 wafers, and 3 is the zone degrees of freedom. The 2 counts the wafers that share each run × zone effect.)"

### NIST rounding claim stated as fact
- severity: nit
- location: cell 26
- problem: "the tiny difference in the fourth decimal is rounding in NIST's software." We do not know that.
- fix: "the tiny difference in the fourth decimal is most likely rounding in NIST's software."

### The down feed rate is introduced and never used
- severity: nit
- location: cell 65
- problem: "two-level settings of the **table speed** [...], the **down feed rate** and the **wheel grit size**". The down feed rate is bolded as a term and then disappears, so the reader waits for it.
- fix: Either add "We leave the down feed rate aside here (exercise 10 can bring it back)" or mention it only as the third factor that makes the 8 combinations (see the labs finding).

### British spellings
- severity: nit
- location: cell 47 ("honour"), cell 61 ("neighbouring")
- problem: The style guide asks for American spelling.
- fix: "honor", "neighboring".

## Writer response

- AI tip check (a) NaN (blocking): fixed with the additive `smf.ols` model on `zone_avg`, or the `furnace_table` ratio.
- Answer in a callout (should): fixed. "So, which machine goes?" is now main text after Welch/Games–Howell, operator reveal included; the callout is gone.
- Story told twice (should): fixed, cell 3 starts with "NIST's Machine Screw Case Study gives the details".
- Aphoristic closers (should): fixed. Removed the closers in cells 36, 50, 52, 61, 63 (bold maxim and last clause), 71 and 74; kept "here the failure *is* the finding" and the one "ask what was varied independently" line in cell 63.
- Theorem proof (should): fixed, now a numbered list with named items; no clash with equation numbers.
- MSB intuition (should): fixed, added the "wobble" paragraph before the algebra.
- AI tip 1 check (should): fixed, part (a) checks the expected mean squares by simulation, part (b) is the label shuffle in plain words.
- "8 labs" from nowhere (should): fixed. Labs and the 2^3 combinations are introduced with the study; the caveat now has its own code cell and the furnace link.
- "Disagree only mildly" (should): fixed with the reviewer's wording.
- Two-factor theory loses the factory (should): fixed, opens with the morning/afternoon question and links to exercise 6; α note added.
- Cadence (should): fixed. Split the long paragraphs (cross term, proof, run comparison), added reactions (😬 after 13%, 😅 after the operator, 😱 after 63.5%, 🧐 after float32; five emoji in total), and added in-text invitations (Tukey alpha, `tukey_hsd` on throughput, lab block).
- History box long (should): fixed, cut to three sentences and moved just before the furnace study.
- Eleven orders of magnitude (nit): fixed with the reviewer's framing (5.4 vs 9.8, and 25.4 pointed to the next table).
- Why care about runs (nit): fixed.
- Tukey/F disagreement (nit): fixed.
- σ = 1.36 before derived (nit): fixed.
- Pythagoras (nit): fixed, own *Note:*.
- Bold for emphasis (nit): fixed in cells 3, 10, 53, 62, 72.
- Bullet list with bold labels (nit): fixed, prose.
- "Here is" tic (nit): partly fixed (cells 3, 11, 18). Cell 31 keeps "Here is the reason for the `ols` above" because the question is already asked at the end of the previous cell.
- Code cells without a set-up sentence (nit): fixed.
- 42/3 constant (nit): fixed.
- NIST rounding (nit): superseded by the float32 explanation.
- Down feed rate (nit): fixed, set aside explicitly.
- British spellings (nit): fixed (honor, neighboring).
