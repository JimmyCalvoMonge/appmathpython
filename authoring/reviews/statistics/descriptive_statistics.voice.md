# Voice review: statistics / descriptive_statistics

Cell numbers are 0-indexed, counting every cell (markdown and code) from the title cell.

Overall: this version is clearly warmer and more like Jimmy than the first. The opening ("Your neighbour's sensor says the air today is "Moderate". Should you believe it?") is concrete and relatable. One dataset carries the theory, and the Applications section answers the opening question with numbers. The failures are run: the `scipy` mode, the `ddof` trap, the Camp Fire day, the unsampled smoke days, the box plot that hides two humps. Reproducing EPA's A/B outlier rule from raw data is a real "Yay" moment. There are five emoji, three invitations to try something, and no banned words or em dashes. The "X, not Y" closer is gone, apart from the deliberate exception. What remains: a habit of ending paragraphs on a moral, with the shared-bias lesson stated five or six times; a few places where a term or fact reaches the reader in the wrong order; and one code cell with no interpretation after it.

---

### The shared-bias lesson is repeated as a moral five or six times
- severity: should
- location: cells 87, 89, 97, 98, 113, 116
- problem: "The robust summaries … do nothing here, because this problem is not a few bad days" (87); "The only way to see a shared bias is to compare with a better instrument" (89); "it came from comparing with a better instrument, which no choice of summary could do" (97); "left untouched a bias that all of them shared, just like the PurpleAir" (98); "And remember the lesson of the sensor: none of this helps against a bias that affects every value" (113); "the best calibration is the one done at your own site" (116). Cell 89 lands the point well. Each later repetition weakens it and reads like a summary of what was just said.
- fix: Keep cell 89 as it is. End cell 97 at "…not on this one. But a big improvement." Cut the last sentence of cell 113. Keep 98 (the history echo) and 116 (new information: the bias is site-specific).

### Paragraph-ending maxims are still a habit
- severity: should
- location: cells 44, 51, 54, 61, 63, 106
- problem: The "X, not Y" form is gone, but many paragraphs still close on a quotable line: "So when someone hands you "the 98th percentile", ask which one." (44); "…that is how measurements end up looking more precise than the instrument that produced them." (51); "That is the power of side-by-side box plots." (54); "If the smokiest days are the ones that were not sampled, no statistic will bring them back." (61); ""The average eruption lasts 3.5 minutes" is correct arithmetic, and it describes a duration you will almost never see." (106). Two or three land. Six reads as a formula, and Gradient Descent states its point and moves on.
- fix: Keep 61 and 106, the two best. Cell 54: drop "That is the power of side-by-side box plots." Cell 51: end at "…makes your spread look smaller than it really is." Cell 44: "So when someone gives you a 98th percentile, it is worth asking how it was computed."

### "Robust" is used 37 cells before it is defined
- severity: should
- location: cell 42 / "The regulator's quantile"
- problem: "That is a robust summary, written into the law." The writer's deliberate exception rests on a technical term that is only defined in bold in cell 79. A first-time reader takes it as the everyday word, and the punchline loses its point.
- fix: Keep the line and add a forward pointer just before it: "A summary that one wild value cannot drag around is called *robust* (we make this precise below). That is a robust summary, written into the law."

### Negative PM2.5 values contradict an earlier sentence
- severity: should
- location: cell 50 and cell 76, item 4
- problem: Cell 50 says "the lower fence is negative, and PM2.5 cannot be". Cell 76 then mentions "the 42 days with zero or slightly negative reference values, down to −1.78 µg/m³". The reader is left wondering which one is true.
- fix: In cell 50: "the lower fence is negative, and a real concentration cannot be." In cell 76: "…slightly negative reference values (near zero, instrument noise can push a reading below zero; the true concentration is not negative)…".

### Skewness is defined with a spread the reader has not met yet
- severity: should
- location: cell 20 / "When do the mean and the median disagree?"
- problem: "divided by the cube of the spread", and the formula's denominator is $(\frac1n\sum(x_i-\bar x)^2)^{3/2}$. Variance and standard deviation only arrive in cell 23, so the reader meets the formula before knowing what its denominator means.
- fix: Add: "(The denominator is the cube of the standard deviation, with divisor $n$, which we define properly in the next subsection. Dividing by it makes $g$ free of units.)" Or move cells 20–22 to the end of the spread section.

### Michelson code cell has no interpretation after it, and its constants are unexplained
- severity: should
- location: cells 98–99 / "🌍 Real world: Michelson and the speed of light, 1879"
- problem: The box says "The cell below shows that…", then the code runs and the notebook jumps straight to the Old Faithful heading. The box interprets the output in advance, which breaks the "sentence before, sentence after" rhythm. `c_in_air = 299792.458 - 12 - 80` is explained only in a code comment, and the prose says just "converted back to his "in air" units".
- fix: Move the last two sentences of the box into a markdown cell after the code: "All three summaries agree to within 3 km/s, and all three are about 150 km/s too high. Only 2 of his 100 values are below the modern value. A hundred careful repetitions made his scatter small and left untouched a bias they all shared, just like the PurpleAir." In the box, explain the constants: "Michelson added 80 km/s to go from air to vacuum and 12 km/s for a temperature correction, so we subtract them from the modern value to compare with his raw numbers."

### Hattie Avenue numbers change between cells without explanation
- severity: should
- location: cells 62–63
- problem: The reader has just learned that "Eight days are flagged" at Hattie Avenue (cell 50). Cell 62 now prints "Hattie Ave, NC: n = 520 … flagged above the fence: 5". Cell 63 explains the different n in a bookkeeping aside ("the national file also includes the days measured by filter samplers…"), but says nothing about 8 becoming 5.
- fix: Either use `ref` for Hattie Avenue in this comparison, or shorten the aside to one sentence that covers both numbers: "The national file averages in a filter sampler at the same site, so it has 520 days instead of 517, and its fence lands at a slightly different place (5 flagged days instead of 8)."

### Robustness is defined after the reader has already seen it twice
- severity: should
- location: cells 59 and 77–79
- problem: The Camp Fire table (cell 59) already shows that the mean and $s$ jump while the median, IQR and MAD do not move. Twenty cells later, the units-slip experiment shows the same thing again, and only then is **robust** named. The second demonstration feels like a repeat, and the term arrives late.
- fix: Name the property at the Camp Fire: "Summaries that barely move, like the median, the IQR and the MAD, are called **robust**; we study them properly below." Then open cell 77 with the units slip as the extreme case: "The fire day was real. What about a value that is simply wrong?"

### The sensor drops out of the theory for about 35 cells
- severity: should
- location: cells 23–41
- problem: The spread section opens with a generic example, "Two instruments can have the same mean and be very different…", even though the story has two real instruments and the opening asked "how much does it scatter". From cell 9 to cell 44 only `ref` is used.
- fix: Cell 23: "Our two instruments are a good example: the time series showed that the sensor's purple dots jump around more than the black ones. How do we put a number on that?" Then add one line to cell 24 printing `np.std(pa, ddof=1)` next to the reference value, with one sentence reading it.

### The opening question is never answered in its own words
- severity: should
- location: cell 92 / "Can you trust the cheap sensor?"
- problem: The notebook opens with "Your neighbour's sensor says the air today is "Moderate". Should you believe it?" Cell 92 gives the answer with numbers (69.2% against 33.7% Moderate days), but never goes back to the neighbour, and the reader has to connect the two.
- fix: Add to cell 92: "So, back to your neighbour's sensor: without a correction, a "Moderate" from it is right only about half of the time. Is the dot on the EPA map any better? It already has the correction of the next subsection applied, as we will see."

### AI tip asks the assistant what the notebook has just explained
- severity: should
- location: cell 69 / "🤖 AI tip: reverse-engineer an outlier rule"
- problem: Cell 68 has just explained both failure modes (relative rule near zero, absolute rule on smoky days). The "What to look for" then expects the assistant to give the same answer, so the tip checks the assistant against the text rather than building understanding.
- fix: Move the tip to right after cell 66 ("Why two conditions?"), before the scatter plot and its explanation, so the reader asks first and checks against the plot. Or change the question: "Is two standard deviations of $p$ a sensible scale when $p$ has heavy tails? What would a MAD-based threshold give?", checked with `my_mad(p)`.

### Two meanings of "bias" not separated
- severity: nit
- location: cell 33 and cell 89
- problem: Cell 33 says "The bias shrinks quickly as $n$ grows" (an estimator's bias). Cell 89 defines **bias** as a systematic measurement error. A first-time reader may take them for the same thing.
- fix: Cell 89: "…a **systematic error**, or **bias**, of the instrument. It is related to the bias of $s$ we met earlier: in both cases the error does not average out."

### Duplicated price and other small cuts
- severity: nit
- location: cells 4, 70, 90, 21
- problem: "The paper gives the price of an outdoor unit as USD 230 to 260" repeats cell 0. The density normalization $n_j/(nh)$ in cell 70 is never used. "Our data are from 2018 and 2019, when the breakpoints were different" (90) and the "ours adjusted" skewness column (21) are detail the reader does not need.
- fix: Drop the price sentence and the density sentence. Keep the breakpoint remark as a short parenthesis. Print only $g$ and `pandas` in cell 21, and mention the adjustment in words.

### Two code cells back to back at the start
- severity: nit
- location: cells 5 and 6
- problem: The load cell and the date-range cell have no sentence between them, and the `head()` output is never read.
- fix: Merge the two cells, or add a line between them: "Each row is a day. The reference column has three decimals, which will matter for the mode."

### "Why 1.5?" answers a different question
- severity: nit
- location: cell 47
- problem: The text computes what the 1.5 implies (about 0.7% of normal data flagged) but not why Tukey chose it.
- fix: "Tukey picked 1.5 as a convenient round number. What it implies for normal data is:"

### Exercise 7 assumes the reader knows about fireworks
- severity: nit
- location: cell 117, exercise 7
- problem: "Fourth of July" gives no hint why those days are interesting.
- fix: "Fireworks fill the air with particles on the Fourth of July…"

### British spelling
- severity: nit
- location: cells 0 and 41
- problem: "neighbour's", "neighbouring". The style guide asks for American spelling.
- fix: "neighbor's", "neighboring".

### The AI tip hint gives away part of Exercise 6
- severity: nit
- location: cell 45 and cell 117, exercise 6
- problem: The hint ("try `lower`, `higher` and `inverted_cdf`") answers the last part of Exercise 6.
- fix: Drop the hint from the tip, or drop that part of the exercise.

## Writer response

- Shared-bias lesson repeated: fixed. It now lands once, in the "systematic error" paragraph of the sensor application. I removed:
  - the "key point" paragraph before the differences;
  - the moral at the end of the correction paragraph;
  - the "remember the lesson of the sensor" sentence in the breakdown section.

  The Michelson echo stays, now in a markdown cell after its code. The final site-specific paragraph stays as well.
- Paragraph-ending maxims: fixed.
  - 44 is reworded to "it is worth asking how it was computed".
  - 51 ends at "smaller than it really is".
  - 54 drops "power of side-by-side box plots".

  The Sacramento and Old Faithful closers are kept as the two allowed.
- "Robust" used before it is defined: fixed. The regulator paragraph now has a one-line forward definition.
- Negative PM2.5 contradiction: fixed.
  - The fence sentence now says "a real concentration cannot be".
  - The log-histogram item explains that instrument noise near zero can push a reading below zero.
- Skewness denominator: fixed. One sentence explains it as the cube of the standard deviation (divisor n), defined in the next subsection, which makes g unitless.
- Michelson cell without interpretation: fixed.
  - The box now explains the +12 and +80 corrections.
  - A markdown cell after the code reads the output.
- Hattie Ave numbers change between cells: fixed. The comparison uses the 517-day `ref`, so it flags 8 days in both places.
- Robustness defined late: fixed.
  - **robust** is now defined at the Camp Fire table.
  - The units-slip section opens with "The Camp Fire day was real. What about a value that is simply wrong?" and refers back to that definition.
- Sensor absent from the theory: fixed.
  - The spread section opens with the two instruments.
  - The cell prints the sensor's s (7.79), and one sentence reads it.
- Opening question never answered: fixed. The last section ends by going back to the neighbor's "Moderate":
  - on the days the sensor said Moderate or worse, the reference agreed on 48.3% of them;
  - the AirNow map applies a correction of this kind;
  - practical advice on when to trust the raw sensor.
- AI tip repeats the text: fixed. The question changed to whether 2s is a sensible scale for a heavy-tailed p, compared with a MAD-based threshold, and the check uses `my_mad(p)`.
- Two meanings of "bias": fixed. A parenthesis now links the instrument bias to the bias of s.
- Duplicated price and small cuts: fixed.
  - The duplicate price sentence and the unused density sentence are gone.
  - The breakpoint remark is now a parenthesis.
  - The skewness cell prints only g and pandas.
- Two code cells back to back: fixed. They are merged, and the sentence before them mentions the three decimals.
- "Why 1.5?": fixed, now "Tukey picked it as a convenient round number. What it implies for normal data is...".
- Exercise 7 fireworks: fixed, the exercise now says why the day is interesting.
- British spelling: fixed (neighbor, neighboring).
- AI tip hint gives away Exercise 6: fixed, the hint is removed from the tip.
