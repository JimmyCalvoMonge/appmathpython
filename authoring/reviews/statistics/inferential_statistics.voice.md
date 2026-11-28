# Voice review: Inferential Statistics

Cell numbers are 0-indexed, counting every cell (markdown and code) from the title cell. For reference: cell 53 is "## Applications and examples", cell 74 is the silicon nitride heading, cell 90 is "## Sensitivity analysis", cell 105 is "## Exercises".

Overall: this rewrite is much better than the previous one. The NHANES thread is relatable and does real work. The opening hook ("Nobody measured the roughly 243 million US adults"), the "three means" warning, and the reveal in cell 59 ("Wait. The CDC's estimate is *outside* our 95% interval [...] Who is wrong?") are the best moments in the statistics section so far. The ceramic thread works for an engineering reader and gives the notebook its best real-data failure (cells 86 to 88). Most findings below are about cadence (a habit of moral-of-the-story closers), a few spots where the difficulty jumps, and some repetition.

---

### Habit of aphoristic closers
- severity: should
- location: cells 15, 23, 33, 48, 66, 88, 99, 102
- problem: The style guide allows one or two balanced one-liners per notebook. This one ends paragraph after paragraph on a quotable moral, and together they make a formula:
  - cell 15: "The $\sqrt{n}$ is what precision costs." (close to the guide's banned example "the price of precision") and "Do not confuse them: one describes the data, the other describes the estimate."
  - cell 23: "With clean, nearly normal data the mean wins."
  - cell 33: "The 95% describes the *player*, that is, the procedure."
  - cell 48: "This is why the plug-in recipe served well for the large samples it was designed for, and failed for the handful of observations of a brewery or a materials lab."
  - cell 66: "Our first interval was correct arithmetic under a false assumption"
  - cell 88: "For an engineer this is the dangerous direction: the normal theory is optimistic on the side that matters."
  - cell 99: "Nothing in the spread of the data warns you; you have to think about how the measurements were made."
  - cell 102: "The $\sqrt{n}$ in equation (1) only fights random error. Systematic error has to be fought by understanding how the data were produced."
- fix: Keep two: the horseshoe line in cell 33 and the cell 66 callback "Gosset's problem of small samples shows up again, hidden inside a survey of thousands of people." Rewrite the others so they end on content. Examples:
  - cell 15, item 2: "To halve the standard error you need four times as many observations, and to gain one decimal digit you need a hundred times as many. That is why the CDC measures thousands of people and not hundreds."
  - cell 23: end at "...as we saw in Descriptive Statistics." Cut the last sentence.
  - cell 88: "...and the bound lands above the true mean. Those are exactly the samples that lead us to accept the lot, so the errors happen on the side an engineer cares about."
  - cell 102: "...and the interval shrinks around it with great confidence. Collecting more data cannot fix this. You have to find the bias, by calibrating the instrument or by understanding how the sample was drawn, as we are about to see with NHANES."

### Opening examples that never come back
- severity: should
- location: cell 0, second paragraph
- problem: "You break five ceramic bars from a new lot [...]. You measure the fill of 30 bottles and want the average fill of the whole production line. You calibrate an instrument with a handful of readings." This is three parallel examples for rhythm, and the bottles and the instrument never appear again. "This is the situation of every analyst, and of every engineer." is also generic.
- fix: "Engineers live with the same problem on a smaller scale. A new lot of ceramic bars arrives, you can afford to break five of them, and from those five you must decide whether the whole lot is strong enough. In both cases we have a **sample**, and we want to say something about a quantity we cannot observe completely."

### Men counted as "them"
- severity: nit
- location: cell 0, first paragraph
- problem: "The CDC's National Health and Nutrition Examination Survey (NHANES) measured 2,690 of them, and 3,307 women". Here "them" refers to US adults, but the 2,690 are men.
- fix: "...measured 2,690 men and 3,307 women between August 2021 and August 2023."

### Measurement-error assumption introduced too early, and θ means two things
- severity: should
- location: cell 3, last paragraph
- problem: "There is a second assumption hidden in $\mu$. Write each measurement as $X_i = \theta + \varepsilon_i$ [...]". This brings in an assumption the reader has no reason to care about until the very last section (cell 100), and that section restates it in full. It also gives $\theta$ the meaning "true value". In cell 20, $\theta$ becomes a generic parameter ("An **estimator** $\hat{\theta}$ of a parameter $\theta$"), and in cell 100 it means "true value" again. The paragraph is also seven sentences long.
- fix: In cell 3, keep only the i.i.d. assumption and the hook "Keep it in mind, because NHANES breaks it on purpose." Move the $\theta + \varepsilon$ decomposition to cell 100, which already derives it. If one forward pointer is wanted: "There is a second weak point, systematic measurement error, which we meet at the end of the notebook."

### "First kind" and "second kind" point the wrong way
- severity: should
- location: cell 15, "Some comments:", item 1
- problem: "Do not confuse them: one describes the data, the other describes the estimate. The CDC's "SE 0.3 cm" is the first kind; the spread of men's heights, about 7.7 cm, is the second." In the sentence just before, "the first kind" is the one that describes the data. The writer means the standard error. A reader meeting the distinction for the first time is told the opposite of what is meant.
- fix: "The **standard error** measures how far $\bar{x}$ typically lands from $\mu$; the standard deviation $\sigma$ measures how far a single person lands from $\mu$. The CDC's "SE 0.3 cm" is a standard error: it is about the estimate. The 7.7 cm spread of men's heights is a standard deviation: it is about the people."

### The reader is left asking "so why do we divide by n-1?"
- severity: should
- location: cell 26
- problem: The notebook shows that $s_n^2$ has the smaller MSE ("about two thirds of the other one!") and concludes "So unbiasedness alone does not make an estimator the best one." The obvious next question is never answered: then why does everyone, this notebook included, use $s$ with $n-1$?
- fix: Replace the closing sentence with an answer: "So why do we keep dividing by $n-1$? Partly convention. Mostly because, for intervals, the divisor does not matter: the t-distribution below is built for $s$, and any other divisor only changes the critical value (exercise 2 shows it for Gosset's $s_n$)."

### Second data cell has no setup, and two terms are undefined
- severity: nit
- location: cells 7 to 9
- problem: The histogram cell (8) follows the loading cell (7) with no sentence in between. Cell 7 prints "skewness" and "excess kurtosis". Neither term belongs to Descriptive Statistics in BOOK_MAP, and cell 9 relies on them ("both about 0.1 in absolute value").
- fix: Add between cells 7 and 8: "Before we use them as a population, let's look at them." In cell 9, gloss the terms once: "(skewness measures asymmetry and excess kurtosis measures tail weight; both are 0 for a normal distribution)".

### "a lower center"
- severity: nit
- location: cell 44, first sentence
- problem: "The histogram has more mass in the tails than the normal curve, and a lower center." A "center" cannot be lower. The writer means the peak.
- fix: "...and a lower peak."

### The t-distribution cell carries too much
- severity: should
- location: cell 44
- problem: One markdown cell holds the question, the Fisher history, the rewrite of $T$, the definitions of chi-square and t, the theorem, the idea of a pivot, the degrees of freedom, and the density with its "what is this?!" note. It is the steepest part of the notebook, and nothing breaks it up.
- fix: Split it into two cells. End the first after the theorem and the pivot paragraph ("...pivots are how confidence intervals are built."). Start the second with the question "And what does $t_\nu$ look like?" followed by the density and the "what is this?!" note. Optionally, add a small code check that `((n-1) * many.var(axis=1, ddof=1) / sigma_h**2).mean()` is close to $n-1 = 3$. That ties part 2 of the theorem to the data.

### NHANES box: generic list and a history quote that does no work
- severity: should
- location: cell 54 (🌍 Real world: NHANES)
- problem: "The anthropometric tables built from these measurements are used in public health research, health and safety policy, clinical practice, and product development." This is a list of four generic uses, which reads as padding. The long NCHS quote about 1960 to 2020 is decoration, except for its last clause about the new sample design. "Height is also the denominator of the body mass index" is inexact, because BMI divides by height squared.
- fix: "Participants are interviewed at home and then examined in mobile examination centers, trailers staffed by technicians who follow a written protocol. After a pause for COVID-19, data collection resumed in August 2021 with a new sample design, and that design will matter to us. Height is measured with a wall-mounted stadiometer "to the nearest 0.1 centimeter". These numbers end up in pediatric growth charts, in car seat and cockpit design, and in every BMI computed in a doctor's office (weight divided by height squared)."

### Taylor linearization jumps in difficulty and hides the setup for the code
- severity: should
- location: cell 64 (🧠 Learning bubble: where does the CDC's 0.3 come from?) and cell 65
- problem: "it treats the weighted mean as a ratio of two weighted totals, linearizes it, and measures how much the totals vary *between PSUs within each stratum*". A reader meeting the standard error for the first time cannot follow this. The line `z = w * (y - mean) / np.sum(w)` is not explained, and neither is "$30 - 15 = 15$ degrees of freedom" (why subtract 15?). The bubble also holds the only setup sentence for cell 65, so in the main text the code cell has no lead-in.
- fix: Keep the PSU and design-effect explanation in the bubble. Move the Taylor paragraph into the main text with plain intuition: "Each person contributes $z_i = w_i (y_i - \bar{x}_w)/\sum w$ to the error of the weighted mean, so the mean is off by about $\sum_i z_i$. We add up these contributions county by county, and measure how much the two county totals in each stratum disagree. Each stratum gives one comparison of two counties, one degree of freedom, so 15 strata give 15 degrees of freedom however many people were measured." Then say plainly that `taylor_se` is the textbook formula and that the CDC's software does the same with more care.

### The Gosset replay repeats the theory and breaks the flow from survey to lab
- severity: should
- location: cells 68 to 73, heading "Replaying Gosset's card experiment on NHANES heights"
- problem: The style guide now asks for history only in short boxes. This is a full application section framed around Gosset, with a long quote about "3000 criminals". Its core experiment (samples of 4, plug-in vs t coverage) already ran in cells 41 to 49. The new content is the shuffle-to-shuffle variation. The section also sits between the NHANES payoff and the ceramic lab, so the reader goes back to small samples of heights just after the survey story ends.
- fix: Move it to the Sensitivity analysis as "### How close to 95% should one run be?" and ask the practitioner's question: "If you validate an interval method on 672 cases and get 93.9%, is the method broken?" Cut the quote to one line, or move it into the existing Gosset box (cell 51). Keep the two-histogram figure and the binomial sd comparison, which are the new results.

### The 600 MPa requirement needs a consequence, and the disclaimers can be shorter
- severity: should
- location: cell 76
- problem: "It is our choice for the example, not a NIST or industry specification. (The manufacturer of this class of material lists its strength as more than 700 MPa, which neither batch reaches on average; [...])" and "NIST does not state the unit of the strengths; [...] so we use MPa." Three hedges in a row slow the start of the best engineering story in the notebook. Meanwhile the reader is never told what happens if a weak lot is accepted.
- fix: "Here is the engineer's version of everything we have done. A new lot arrives, to be ground into valve seats. If its mean strength is too low, parts crack in service; if we reject a good lot, we scrap material and lose a week. Breaking bars costs time and material, so we can afford 5, or perhaps 10. We will use a requirement of 600 MPa for the mean strength (our choice for the example; NIST does not state units, and its related report points to MPa)." Move the manufacturer's 700 MPa remark to a *Note:* or cut it.

### The acceptance AI tip gives away the answer and repeats the notebook
- severity: should
- location: cell 82 (🤖 AI tip: acceptance arithmetic)
- problem: The prompt asks for exactly the computation the reader saw in cells 80 and 81, and "What to look for" states the answer ("The bound is about 563, so the lot is not accepted"). The useful part, the probability of passing with 10 bars, is tucked into the last sentence. The notation $t_{0.05,4}$ also flips the main text's $t_{4,0.05}$.
- fix: Lead with the question the reader cannot answer yet. **Try asking:** "A supplier's lots have a true mean strength of 611 MPa and a standard deviation of about 62 MPa. We accept a lot if the one-sided 95% lower confidence bound from n test bars is at least 600 MPa. How likely is acceptance with 5, 10 and 30 bars? Show your reasoning." **What to look for:** a computation based on the noncentral t-distribution or a simulation, and probabilities that are low (well under 50% even at 30 bars). Be suspicious of answers that say a lot above 600 MPa "should pass". **How to check it:** the acceptance simulation above, `accept[2]`. Use $t_{4,0.05}$ throughout.

### Clustering section misses the ceramic labs
- severity: should
- location: cells 97 to 99, heading "Independence: clustered samples"
- problem: The section uses synthetic clusters and ends with "The same happens with measurements made in batches, on the same day, or in the same lab". The ceramic data already has eight labs with 30 bars each, and the acceptance test used "the first five that lab 1 tested". The real case sits in the notebook unused.
- fix: After the simulation, add a short real check: "Our ceramic bars were tested in eight labs. Are bars from the same lab more alike?" Compute the lab means within batch 2, or an intraclass correlation from a one-way variance decomposition, which can be a pointer to Analysis of Variance. Then say what that does to a bound built from five bars of one lab. Even if the effect turns out small, the reader sees how to ask the question of real data.

### Last paragraph restates the nonresponse caution
- severity: should
- location: cell 104
- problem: "Any bias that the weights do not remove stays in the estimate, and no interval computed from these data can reveal it." Cell 66 already said "If the people who stayed home differ in height from those who came, no interval computed from the data will show it." The notebook ends on a repeat.
- fix: End cell 104 with something new. Suggestion: "The weights remove the part of the error we know about, the age oversampling. With only a quarter of the selected people coming to the exam, the part we do not know about is the one to worry about, and that is a question for the design of the survey, not for the formula of the interval." Or cut the paragraph after its third sentence. If cell 104 keeps the remark, drop the last sentence of cell 66.

### Design-effect formula appears in output before the text explains it
- severity: nit
- location: cells 98 and 99
- problem: The printed line "design effect 1 + (k-1) rho = 1.38" shows a formula that cell 97 never introduced. Cell 99 explains it afterward.
- fix: Add one sentence to cell 97: "For clusters of size $k$ the variance of the mean is multiplied by the **design effect** $1 + (k-1)\rho$ (the same quantity the CDC's 3.69 measured), and we print it next to the coverage."

### The weak-tail claim is not computed
- severity: nit
- location: cell 89
- problem: "batch 1 has a comfortable mean, and yet 8% of its bars broke below 600 MPa" is the punchline, but no code computes it. "Aerospace allowables" is undefined jargon.
- fix: Compute it in a one-line cell (`np.mean(batch1 < requirement)`) or in the cell 77 printout. Gloss the jargon: "Aerospace design values ("allowables") use the second kind."

### Acceptance probability: point to power
- severity: nit
- location: cell 85
- problem: The reader has just seen a good lot rejected 93% of the time. The notebook explains the burden of proof well but does not name the idea the reader will meet next.
- fix: Add: "The probability of accepting a good lot is the **power** of the rule, and Hypothesis Testing shows how to choose $n$ to make it large."

### Blood-pressure setup does not say what we will check
- severity: nit
- location: cell 94
- problem: The setup describes the data but not the question the code answers, which is on which side the misses fall.
- fix: End with: "Does the t-interval still cover 95%, and when it misses, does it miss on both sides equally?"

### Register is a bit drier and denser than the reference
- severity: nit
- location: whole notebook (cells 3, 23, 66, 89 in particular)
- problem: Several paragraphs run 6 to 8 sentences, against the guide's 2 to 5, and there are two emoji and one "Yay!" in about 100 cells. Gradient Descent is looser and warmer. The places where the voice fits best are the short exclamations ("Wait.", "Nobody rejects a lot for being too strong.", "That is a big failure. 😬").
- fix: Split the long paragraphs at their natural turns. Add one or two light touches at real moments of satisfaction, for example after reproducing the CDC's 175.065 and 0.287 in cell 66 ("We got the CDC's numbers! 🤗").

## Writer response

- Habit of aphoristic closers: fixed. I kept two: the horseshoe line ("The 95% describes the *player*...") and the "Gosset's problem of small samples shows up again" callback.
  - Cell 15: item 1 was rewritten as suggested, and item 2 now ends on why the CDC measures thousands of people.
  - Cell 23: the last sentence is cut.
  - Cell 48: replaced with "The plug-in recipe had been built for large samples."
  - Cell 66: replaced with a plain statement of which assumption failed.
  - Cell 88: rewritten as suggested.
  - Cell 99: the closer is gone; the paragraph now ends on the NHANES design effect, followed by the ceramic lab check.
  - Cell 102: rewritten as suggested.
- Opening examples that never come back: fixed with the suggested ceramic-only paragraph.
- Men counted as "them" (nit): fixed.
- Measurement-error assumption too early, and θ means two things: fixed. Cell 3 keeps only the i.i.d. hook and a one-line forward pointer. The θ + b decomposition now appears only in the systematic-error section, so θ is a generic parameter everywhere else.
- "First kind / second kind" reversed: fixed with the suggested wording.
- "Why do we divide by n−1?": fixed, with the suggested answer (convention, and the divisor only changes the critical value; exercise 2).
- Data cell without setup, terms undefined (nit): fixed. Added a setup sentence and glossed skewness and excess kurtosis.
- "A lower center" (nit): fixed, now "lower peak".
- t-distribution cell carries too much: fixed. It is split after the pivot and degrees-of-freedom paragraph. A code check that (n−1)s²/σ² has mean 3 was added (3.004), and the second cell opens with "And what does $t_\nu$ look like?".
- NHANES box generic list and history quote: fixed. The 1960–2020 quote is cut, keeping only "using a new sample design", and the list of uses is shortened. BMI is now described as weight divided by height squared. I did not use the suggested "pediatric growth charts, car seat and cockpit design", because those uses are not in the brief's sources.
- Taylor linearization jump: fixed. The bubble now only explains PSUs, strata and the design effect. A main-text paragraph gives the $z_i$ intuition and why there are 15 degrees of freedom, and leads into the `taylor_se` cell.
- Gosset replay repeats the theory and breaks the flow: fixed. It moved to the sensitivity analysis as "How close to 95% should one run be?", framed by the validation question (is 93.9% on 672 cases a broken method? It is about 1.3 standard deviations from 95%). The Gosset quote is shortened and moved into the Gosset box.
- 600 MPa needs a consequence, and the disclaimers are long: fixed. The scenario is labelled illustrative: a rejected lot goes back to the supplier and costs a week of production, and an accepted weak lot means parts that crack in service. The disclaimers are condensed, and the 700 MPa remark is now a *Note:*.
- Acceptance AI tip gives away the answer: fixed with the suggested power-style prompt. The check points to `accept[2]`, and the notation is $t_{4,0.05}$.
- Clustering section misses the ceramic labs: fixed. Added a real check on the eight labs: the spread between labs is 10 to 12 MPa, ρ ≈ 0.03, and the design effect for 5 bars from one lab is about 1.1, which agrees with NIST's "reasonable to treat the labs as homogeneous". The text notes that lab and grinding effects are mixed together and points to ANOVA. I kept the synthetic simulation because it introduces ρ and the design-effect formula.
- Last paragraph restates the nonresponse caution: fixed. Cell 66 dropped its last sentence, and cell 104 ends with the suggested new point (design of the survey vs formula of the interval).
- Design-effect formula printed before it is explained (nit): fixed, it is introduced in the setup cell.
- Weak-tail claim not computed (nit): fixed. The share of bars below 600 MPa is printed (8.3%), and "allowables" is glossed.
- Point to power (nit): fixed.
- Blood-pressure setup (nit): fixed with the suggested question.
- Register drier and denser (nit): partly fixed. I added "We got the CDC's numbers! 🤗" and split the long t-section and ceramic paragraphs. Other long paragraphs are left as they are; splitting them further would mostly cut through running arguments.
