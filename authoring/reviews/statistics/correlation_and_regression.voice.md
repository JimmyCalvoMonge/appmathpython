# Voice review: statistics / correlation_and_regression

Cell numbers are 0-indexed and count every cell, markdown and code, starting from the title cell.

Overall: this is one of the strongest drafts so far. The opening asks an engineer's questions, and the notebook answers them in order. "So the monitor is basically perfect, right? Hold on." and "For a calibration that question is absurd: of course the monitor responds to ozone!" are pure Jimmy. Every hand computation is checked against NIST's certified values. The best teaching moment (R² = 0.99999 together with a real 0.21 % scale error) gets the space it deserves, and failures are run on purpose: the parabola, the bad point, the paired t-test, extrapolation, the typo. No banned words or phrases appear. Two things hold it back. The Galton material is still a full application section, which the updated guide and the author's decision rule out. And the text has a habit of ending paragraphs on a quotable balanced line. Below those come a few accuracy and clarity slips.

---

### Galton is still a full application section; shrink it to a history box and let the sensor re-test carry regression to the mean
- severity: blocking
- location: cells 62 (from heading "Galton and the origin of the word "regression"") to 67, plus cross-references in cells 0, 3, 21, 22, 52, 79, 80
- problem: The style guide now says historical experiments appear "as short history boxes that explain where an idea came from, not as the main example", and the author has decided that Galton shrinks to a box on the origin of the word. Right now Galton has his own subsection: a long 🌍 box, the Plate X image, a paragraph on ellipses, two code cells that load and plot 928 children, a cell that checks the product of slopes, an AI tip, and Exercise 8. The sensor re-test simulation (cells 67 to 69), which is the recent and relatable version of the same idea, comes in as an afterthought: "Regression to the mean is not only a fact about heights; it is a trap for anyone who selects by a noisy measurement."
- fix: Restructure in this order and keep the equation numbers (15), (16), (17):
  1. **Replace the heading and the Galton text in cell 62** with a question-driven subsection built on the sensors:

     "### Re-testing the worst sensors: regression to the mean

     Here is a situation every test lab meets sooner or later. A lab tests a batch of 2000 sensors, flags the 5 % with the largest errors, and re-tests them a week later without touching them. What do you expect the second test to say? Let's simulate it: each sensor has a true bias drawn from a normal distribution, and each test adds independent noise of the same size."

  2. **Move the code of cell 68 here**, unchanged, and add a scatter plot so that the section still has its picture (it replaces Galton's two-lines plot):
     ```python
     b0, b1 = least_squares_line(test1, test2)   # test 2 on test 1
     c0, c1 = least_squares_line(test2, test1)   # test 1 on test 2
     t = np.linspace(-4, 4, 2)
     plt.scatter(test1, test2, s=4, alpha=0.3, label="all sensors")
     plt.scatter(test1[worst], test2[worst], s=8, c="tab:red", label="flagged after test 1")
     plt.plot(t, t, "k:", label="test 2 = test 1")
     plt.plot(t, b0 + b1 * t, "r", label=f"test 2 on test 1, slope {b1:.2f}")
     plt.plot(c0 + c1 * t, t, "g", label=f"test 1 on test 2, slope {c1:.2f}")
     plt.xlabel("error in test 1"); plt.ylabel("error in test 2")
     plt.title("Re-testing without repairing anything")
     plt.legend(fontsize=8); plt.show()
     print(f"product of the two slopes: {b1 * c1:.3f}   r^2: {pearson_r(test1, test2)**2:.3f}")
     ```
  3. **Interpret, and derive equation (15) here** (reuse the text of cells 65 and 69):

     "The flagged sensors "improve" from an average error of 2.96 to 1.72, and nobody touched them. Why? Rewrite equation (7) in standardized units, measuring each variable in standard deviations from its mean: [equation (15)]. Since $|r| < 1$, the predicted second result is always *fewer standard deviations* from the mean than the first. With $r \approx 0.53$ between the two tests, a sensor three standard deviations out in test 1 is predicted only about 1.6 out in test 2. Nothing pulled the sensors back towards zero: the spread of test 2 is the same as the spread of test 1. We flagged them partly for bad luck in the first test, and the second test draws new luck. This is **regression to the mean**, and it is why any before-and-after comparison on units selected for being extreme needs a control group.

     Now look at the green line. Regress the other way, test 1 on test 2, and you might expect a slope of $1/0.53 \approx 1.9$. It is about 0.5 again: the sensors that look worst in test 2 also looked better in test 1. Both directions regress. Equation (7) explains why: the two slopes are $r\,s_y/s_x$ and $r\,s_x/s_y$, so their product is $r^2$, and the two lines coincide only when $|r| = 1$. This is also why inverting our calibration line and regressing $x$ on $y$ gave slightly different answers in the previous subsection."

  4. **The history box**, right after:

     ````
     ```{admonition} 🌍 Real world: where the word "regression" comes from
     :class: note

     Nothing goes backwards when we fit a line, so why "regression"? The name comes from Francis Galton. In 1877 he noticed that sweet peas grown from very large or very small seeds produced seeds that were, on average, less extreme than their parents, and he called the effect "reversion". To look for it in people he collected family records, offering prizes for them, and in 1886 he published "Regression Towards Mediocrity in Hereditary Stature": 928 adult children against the average height of their parents, the "mid-parent". His law: "the height-deviate of the offspring is, on the average, two-thirds of the height-deviate of its mid-parentage". That is equation (15) with a slope below 1, and the word stuck to every least-squares line since. Galton also saw the converse we just met with the sensors: it "does not in the least follow" that the parents' deviation is 3/2 of the child's. He named "co-relation" in 1888, and Karl Pearson gave formula (2) in 1896. Galton was also the founder of eugenics and drew social conclusions in this same paper. His statistics outlived that program, which is rightly rejected today.
     ```
     ````
     The Plate X image can stay under the box with its caption if you want one historical picture. Cut the paragraph on ellipses and vertical tangents. Without the data it means nothing to the reader.

  5. **Rewrite the AI tip of cell 67** for the sensors: "**Try asking:** "I tested 2000 sensors twice. The slope of test 2 on test 1 is 0.5. Why isn't the slope of test 1 on test 2 equal to 2?" **What to look for:** both slopes are $r$ times a ratio of standard deviations; their product is $r^2$; least squares minimizes vertical distances in one fit and horizontal ones in the other. An answer that blames rounding or "noise in the data" has missed the point. **How to check it:** compute both slopes with `least_squares_line` on `test1, test2` and compare their product with `pearson_r(test1, test2)**2`. Then do the same on the Norris data, where $r$ is almost 1 and the two slopes are almost reciprocal."
  6. **Delete** cells 63, 64 and 66 and the Galton parts of cells 65 and 67.
  7. **Cross-references:**
     - Cell 0: "Along the way we will meet Francis Galton … and Francis Anscombe …" → "Along the way we will see why fitting a line is called "regression" at all, and meet four tiny datasets that Francis Anscombe built in 1973 to show why you should never trust these numbers without a plot."
     - Cell 21: "In the Galton example below parents' heights come before their children's, so the direction is clear, but notice that it is the biology that tells us so, not the value of $r$." → "When we set $x$ ourselves the experiment settles the direction. The value of $r$ would be exactly the same if we swapped the two columns."
     - Cell 22, comment 2: "Equation (7) will explain Galton's "regression" below." → "Equation (7) will also explain where the word "regression" comes from."
     - Cell 52: "(we will see why with Galton in a moment)" → "(we will see why when we meet regression to the mean)".
     - Cell 79, Exercise 8: replace it with "**Restriction of range.** In the sensor simulation, keep only the sensors whose first test is between −1 and 1 and compute the correlation between the two tests. Is it larger or smaller than 0.53? Explain the result with equation (7) and what happens to $s_x$ when you restrict the range of $x$."
     - Cells 3 and 80: move the Hanley link from Useful links to References. Keep Galton 1886 and 1888 and Pearson 1896 as history references, and drop the "Table as distributed in the R package HistData" line, the data file and its `DATA_SOURCES.md` entry.
     - Cell 5: the seed `1886` is a Galton joke that no longer lands. Any seed will do.

### A habit of aphoristic closers
- severity: blocking
- location: cells 4, 11, 17, 21, 37, 46, 61, 62, 65, 75, 78
- problem: The guide now bans ending paragraphs on balanced "X, not Y" lines or quotable one-liners as a habit, and this notebook has about a dozen: "the unit is our inference, not part of the certified data" (4); "it is the reason $r$ behaves so nicely" (11); "Both answers are right, they just answer different questions" (17); "Ranks are blind to *size*, and here that blindness hurts" (21); "No amount of calibration removes the noise of tomorrow's measurement" (37); "That is an engineering question, not a statistical one" (46); the plot title "A perfect fit inside the range, a bad guess outside" (61); "Extrapolation is a failure that the data cannot show you; only knowledge of the instrument can" (62); "It is a consequence of imperfect correlation" (65); "The numbers summarize; only the plot tells you whether the summary is describing the data you have" and "A good calibration design is one where no single point can decide the answer" (75); "Points with large hat values deserve the most careful recording" (78). Each one is fine on its own. Together they become the notebook's rhythm, and that rhythm reads as generated.
- fix: Keep at most two, for example the extrapolation one and the R² one in cell 46. Rewrite or cut the rest:
  - 4: "Keep in mind that the unit is our inference: NIST does not certify it."
  - 11: cut the sentence; comment 2 already makes the point.
  - 17: "Spearman says 1 because the curve never goes down. Pearson says less than 1 because the curve is not a line. They measure two different things."
  - 21: "Ranks throw away the size of a disagreement, and here that is exactly the information we needed."
  - 37: "The PI never gets narrower than about $\pm t\,s$, however many calibration points we take, because tomorrow's reading has its own noise."
  - 46: "Does the error matter in practice? That depends on what the monitor is used for."
  - 61: plot title "Line fitted on 0-1000 ppb, used at 2000 ppb".
  - 75: cut both sentences (see the separate finding).
  - 78: end on the residual: "… while at the ends of the range it tilts the line the most."

### Correlation vs causation is one paragraph with an example no one would get wrong
- severity: should
- location: cell 21 / heading "Correlation is not causation"
- problem: The notebook owns this topic, but the only example is "Does the NIST reading *cause* the customer's reading? Of course not." No reader would think it does, so the section confirms a slogan and shows no failure. Every other idea in the notebook is broken on purpose. This one is not.
- fix: Use the ozone story, which has a famous confounder built in. Ozone forms in sunlight and heat, so on hot days both ozone and electricity demand (air conditioning) go up. "Does running air conditioners make ozone?" is a question a reader might really ask. Simulate 365 days with one seed: temperature drives both ozone and electricity load, add independent noise, show a scatter with $r \approx 0.7$, then show that within days of similar temperature (for example 28 to 30 °C) the correlation nearly vanishes. One code cell, one plot, and the word **confounder** gets a real meaning. Close by inviting the reader to try it: "Change the slice of temperatures and watch $r$ come back."

### Spearman's "swap" sentence is wrong as written
- severity: should
- location: cell 21 / first paragraph
- problem: "Spearman counts a swap between 0.2 and 0.3 ppb exactly as much as a swap between 300 and 900 ppb." Swapping a reading at 300 ppb with one at 900 ppb moves both ranks by about 20 places and costs a lot in $\sum d_i^2$. What is true is that swapping two *neighboring* values costs the same anywhere on the scale. A careful reader who tries the arithmetic will be confused.
- fix: "Spearman counts a swap of two neighbors at 0.2 and 0.3 ppb exactly as much as a swap of two neighbors at 998 and 999 ppb: in both cases two ranks trade places by one."

### "No library will ask it for us" is not true
- severity: should
- location: cell 37 / first paragraph
- problem: "The question we care about is $H_0: \theta_1 = 1$, and no library will ask it for us." `statsmodels` tests it in one line (`ols.t_test("x1 = 1")`). The guide also asks us to build by hand first and then compare with the library. Cell 45 builds `t_test_coefficient` but never makes that comparison.
- fix: "… and the default output will not ask it for us. We do it by hand in the applications below." Then, after the code of cell 45, add: "`statsmodels` agrees if we ask it the right question:" with `print(ols.t_test("x1 = 1"))` and one sentence noting that $t = 4.93$ again.

### Fieller's $g$ arrives without intuition
- severity: should
- location: cell 48 / paragraph "Squaring both sides gives a quadratic inequality …"
- problem: $g = t^2 s^2 / (\hat\theta_1^2 S_{xx})$ shows up as a strange-looking expression, and the reader is only told that the interval is fine "when $g$ is small". The meaning comes two cells later, and only partly.
- fix: Add one line right after the definition: "*Note: what is this?!* Since $\operatorname{SE}(\hat\theta_1) = s/\sqrt{S_{xx}}$, this is just $g = \bigl(t\,\operatorname{SE}(\hat\theta_1)/\hat\theta_1\bigr)^2$: the squared relative uncertainty of the slope, scaled by $t$. When the slope is known to a fraction of a percent, $g$ is tiny. When the uncertainty of the slope is as large as the slope itself, $g \geq 1$ and we cannot even tell whether the line goes up."

### Muddled sentence about which intervals are too wide
- severity: should
- location: cell 58 / second paragraph
- problem: "So the prediction interval at 300 ppb is a bit too wide for low readings and too narrow near 1000 ppb." A single interval at 300 ppb cannot be too wide for low readings and too narrow at 1000 ppb at the same time.
- fix: "So our prediction intervals use one noise level for every concentration: they are a bit too wide at low concentrations and a bit too narrow near 1000 ppb."

### Code cells back to back with nothing in between
- severity: should
- location: cells 5 and 6; cells 76 and 77
- problem: Cell 5 prints the first rows of the data, and cell 6 immediately plots them. No sentence reads the table (which column is $x$, what a reading of 0.1 ppb means) or sets up the scatter. Cells 76 and 77 do the same: the printed comparison of the typo run is not interpreted before the plot.
- fix: Between 5 and 6: "Each row is one ozone level, measured by both instruments: the first row is zero air, where both read a few tenths of a ppb. Let's plot one against the other, with the line $y = x$ that a perfect monitor would follow:". Between 76 and 77: "The slope moved exactly as equation (17) predicted, and the test of $\theta_1 = 1$ no longer rejects. Would we have caught the typo? Let's look at the residuals, and at how much the same error would move the slope at other positions:".

### Least-squares history box breaks the derivation and runs long
- severity: should
- location: cell 22 / "🌍 Real world: a method born in astronomy"
- problem: The box sits between "minimizes the sum of the squared residuals" and "How do we find the minimum of equation (5)?", so the reader leaves the argument just before the calculus. It is also seven sentences, and Ceres, von Zach and Adrain are a tangent. Under the new guide, history boxes should be short.
- fix: Move it after equation (6) and the "Some comments" list, and cut it to three sentences: "Least squares was invented to fit curves to noisy astronomical measurements. Legendre published it in 1805 for comet orbits, and Gauss in 1809, claiming he had used it since 1795 (his 1801 prediction let astronomers find the lost asteroid Ceres again). Two centuries later NIST still certifies statistical software on exactly this computation, with datasets like `Norris`."

### The "moral" paragraph restates an earlier one
- severity: should
- location: cell 75 / paragraph "The moral of the quartet is the one we promised at the start …"
- problem: This repeats cell 15 ("the moral will be the same: always plot first") and closes the section with a summary of itself, which the guide lists as a banned structure.
- fix: Cut the paragraph. The leverage paragraph before it, which ends on the Norris hat values, already moves into the sensitivity section well.

### Theorem before its recall bubble
- severity: should
- location: cell 31 / "Theorem." and "🧠 Learning bubble: t-tests and intervals, recalled"
- problem: The theorem uses "a chi-square distribution with $n-2$ degrees of freedom" and $t_{n-2}$, and the bubble that recalls what a t-statistic and a p-value are comes *after* it. A reader meeting this for the first time hits the hardest part of the notebook before the reminder.
- fix: Put the bubble right after "Normality (assumption 5) gives us the full distribution:" and before the theorem, and add one sentence to it: "The chi-square and $t$ distributions themselves are introduced in Inferential Statistics; here we only need that $t_{n-2}$ is a bell curve with heavier tails, which gets closer to the normal as $n$ grows."

### The simulation check is circular, and the text does not say so
- severity: nit
- location: cell 35 / "The formulas work, *when the assumptions hold*."
- problem: The simulation draws data *from* the assumptions, so it checks our algebra, not the assumptions. "It is the tool to use when you doubt an assumption" is true only once you change the simulation, which the text does not say here.
- fix: "Of course, we generated the data from the assumptions, so this checks our algebra, not the assumptions. To test an assumption, simulate data that break it. You will do that in Exercise 6 with noise that grows with concentration."

### Bold used for emphasis
- severity: nit
- location: cell 46 ("reads about **0.21 % high**"), cell 50 ("about **299.63 ppb**"), cell 78 ("**One typo in 36 numbers makes a real calibration error invisible.**")
- problem: The guide keeps bold for terms defined for the first time.
- fix: Drop the bold. In cell 78, rewrite as plain prose: "A single typo among 36 numbers has hidden a real calibration error."

### Bold-label lists where prose would do
- severity: nit
- location: cell 41 / "Reading the residuals"; cell 73 / "Four completely different situations:"
- problem: Every item starts with a bold label. Assumptions 1 to 5 in cell 31 are fine, because they are referred to by number later. The diagnostics list and the Anscombe list read better as short paragraphs.
- fix: Cell 41: "We look at three pictures. Residuals against $x$ should look like a horizontal band: a curve means the relation is not linear (assumption 1), and a funnel means the variance is not constant (assumption 4). Points far from the band are outliers, like the "line with one bad point". And a normal QQ plot, the sorted residuals against normal quantiles, should be a straight line (assumption 5). A fourth check, residuals in time order, would catch drift (assumption 3), but the order of the Norris file is not known to be the time order." Keep the Anscombe list numbered but without bold labels ("1. Dataset I is what the summaries suggest …").

### Dangling data credit line
- severity: nit
- location: cell 4, last line
- problem: "Data: NIST Statistical Reference Datasets, Norris (SRD 140)." sits alone at the end of a prose cell, like a figure caption with no figure.
- fix: Fold it into the first sentence: "We start with the data, from NIST's Statistical Reference Datasets (`Norris`, SRD 140)."

### A claim that the reader could test but is not invited to
- severity: nit
- location: cell 54 / "With noisier data the difference is not negligible, and the two methods answer different questions."
- problem: The claim is stated without being shown. A one-line invitation turns it into something the reader does.
- fix: "With noisier data the difference is not negligible. Try it: add `rng.normal(0, 30, n)` to `y`, and compare the two answers at 300 ppb again." Add one more invitation like this in the extrapolation cell (61): "Change the `1e-4` in `hypothetical_response` and see how much curvature it takes before the residuals inside 0-1000 ppb notice it."

## Writer response

1. Galton still a full application section (blocking): fixed as proposed.
   - The new subsection "Re-testing the worst sensors: regression to the mean" has the simulation, a two-lines scatter plot, and equation (15) derived from it.
   - The two-slopes/$r^2$ argument now runs on the sensors.
   - The 🌍 history box on the origin of "regression" keeps the Plate X image and caption. The ellipse paragraph is cut.
   - The AI tip is rewritten for the sensors. Exercise 8 is replaced by the restriction-of-range exercise on the sensors.
   - All cross-references are updated: intro, causation, comment 2, and the inverse-regression note.
   - Hanley moved to References; the HistData line was dropped; the seed changed from 1886 to 2025. All random-dependent numbers were re-read and updated.
   - I did not touch `DATA_SOURCES.md` or the data file (outside my files); the coordinator has been told the Galton CSV is now unused.
2. Habit of aphoristic closers (blocking): fixed. I applied the suggested rewrite or cut for cells 4, 11, 17, 21, 37, 46, 61 (plot title), 75 and 78, plus the Galton one, which went away with the restructure. Two are kept: the $R^2$ line ("does not mean 'no correction needed'") and the extrapolation line.
3. Correlation vs causation (should): fixed. A new 365-day synthetic simulation where temperature drives both ozone and electricity load: r = 0.80 overall and 0.15 within 28–30 °C, with a scatter plot, **confounder** defined, and the "change the slice" invitation. The Norris common-cause remark is kept as a second, shorter example.
4. Spearman swap sentence (should): fixed with the neighbours wording.
5. "No library will ask it for us" (should): fixed. The text is corrected, and an `ols.t_test("x1 = 1")` cell with an interpretation sentence follows the hand test.
6. Fieller's g without intuition (should): fixed. Added the "*Note: what is this?!*" paragraph (g as the squared relative uncertainty of the slope).
7. Muddled sentence on interval width (should): fixed (merged with the math reviewer's wording).
8. Code cells back to back (should): fixed. Added a connecting sentence between the data head and the scatter, and between the typo printout and its plots.
9. Least-squares history box (should): fixed. It was moved after equation (6) and its comments, and cut to three sentences.
10. "Moral" paragraph restates cell 15 (should): fixed (cut, along with "A good calibration design..." line).
11. Theorem before the recall bubble (should): fixed. The bubble now comes before the theorem, with the chi-square/t sentence added.
12. Circular simulation (nit): fixed with the suggested wording.
13. Bold for emphasis (nit): fixed in all three places.
14. Bold-label lists (nit): fixed. The diagnostics list is now prose, and the Anscombe list is numbered without bold labels.
15. Dangling data credit (nit): fixed (folded into the first sentence).
16. Untested claims (nit): fixed. The inverse-regression note has the `rng.normal(0, 30, n)` invitation. For extrapolation, the invitation asks the reader to move the start of the bend down to 700 ppb, not to change `1e-4`. With the bend at 1000 ppb, no amount of curvature is visible inside 0–1000 ppb, so changing `1e-4` would show nothing.
