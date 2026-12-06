# Style guide

Every notebook in this book should read as if Jimmy wrote it. The reference is `src/09.Optimization/gradient_descent.ipynb`. Read it end to end before writing or reviewing anything. This guide describes what makes that notebook work, with quotes from it, so the voice can be reproduced on topics it never covered.

## Who we write for

Science and engineering professionals and students who want to understand applied mathematics and use it. They are not afraid of a theorem, a derivation or a matrix, but they did not come for proofs for their own sake. They want to know **what an idea is for, why it works, when it fails, and how to compute it**. Many of them already use AI tools; the book gives them enough understanding to use those tools well and to notice when the tools are wrong.

The goal is that a reader who goes through a notebook end to end is left with few questions. Clear, concise, and detailed where detail is needed.

## The voice

### We, talking to you

The narrator is "we" (the authors, and the reader along with them). The reader is "you". The tone is a professor explaining at the board to a class they like: warm, direct, sometimes playful, never sloppy.

> "Let's see how this algorithm behaves with our example function $f(x)=x^3-3x^2+2x-1$ from above."

> "Feels nice to implement an algorithm from scratch doesn't it?"

### Start from the core of the subject

Every notebook, and every section page, opens with the subject itself: what it is, what problem it solves, and why that problem matters in applied mathematics, stated in general terms. Gradient Descent opens like this:

> "Finding the minima of general functions is an extremely important task in many use cases of applied mathematics."

It then places the subject in a field of application, still in general and mathematical terms (a model $f(X,\theta)$, a loss function, a set of training observations), asks the question the notebook answers, and only then names the method:

> "So, finding function minima seems to be very important, but, how do we find these minima for functions in general?"

Concrete examples, datasets and stories come **after** the subject is established, never as the opening. The first paragraph must not be a scene, a news-style hook, a date, an "Imagine…", a question addressed to the reader about their daily life, or a list of examples. Those openings read as generic and machine-written; opening with the subject reads as academic and professional.

The same applies inside a notebook: before a new subsection's formulas, one or two sentences say what problem they solve, in general terms, before any example.

### Questions drive the transitions

Sections are linked by the question the reader would naturally ask next. This is the main tool for moving forward without sounding like a list of topics.

> "This is an option to find the local minima of $f$, and it is sort of a *naive* approach […] But, is there another approach? Something perhaps more *clever*? 🤔"

> "The main question posed at proposing such models is **what is the best selection of the $\theta$ parameter(s)?**"

> "How do we do that? Well with Gradient Descent of course!"

### Start from what the reader knows

Recall the prerequisite briefly and explicitly, then build on it. Do not re-teach it.

> "As we saw in Calculus 101 at college, we can compute the gradient of $f(x)$ and find points at which this gradient is zero. Remember that for a differentiable function […]"

Often the "textbook" approach comes first (solve $f'(x)=0$ with Newton-Raphson), and the method of the notebook is introduced as the better idea. This shows why the method exists.

### One analogy that carries the idea

Use one strong, physical analogy for the central idea, told as a small story, and then map it back to the mathematics explicitly.

> "*Imagine you find yourself at a mountainous terrain, blindfolded […] feel the ground surrounding you, move in the direction that has the steepest slope downwards […]*"
>
> "The mountainous terrain in this case is the graph of our function, and the valley we look for is the desired local minimum of our function."

Do not stack several analogies for the same idea.

### Formula, then "Some comments:"

After an algorithm, definition or formula, walk through its pieces in a numbered list headed "Some comments:". Each item names the piece in bold the first time it appears and says what it does and why it matters.

> "2. The value of $\alpha$ is known as the **learning rate** and it controls how strongly should be our movement at each step. You could move just a little bit in the direction of steepest descent, or be more bold and move more aggressively!"

### Explain the strange-looking things

When a formula looks unmotivated, say so and explain the intuition.

> "*Note: what is this?!* This function has an intuitive explanation if we take a look at the functions $-\log(z)$ and $-\log(1-z)$. […]"

### Show the failure, not only the success

A method is understood when the reader sees it break. Run the bad case and print or plot it: a learning rate that is too small (the plot titled "We are moving too slow!"), one that is too large (the sequence that explodes to $-5.5 \times 10^9$), an initial point that lands in the other minimum.

> "This serves as an example of the needed caution with the learning rate determination and the tradeoff between stability and performance when selecting this parameter."

### Be honest about results

When our implementation disagrees with the library, or a parameter was hard to find, say so plainly and give the likely reason.

> "Note the parameters used for $\alpha$, the tolerance, the max number of iterations and the initial vector. It is difficult to find these and you might start trying other values and see errors or results that are strange."

> "You will notice that the coefficients are different. This might be due to our algorithm converging to another minimum, or not enough convergence speed."

### Invite the reader to do things

> "We encourage you to try to come up with a function to do this using the gradient descent algorithm."

> "Try this implementation with other examples and compare with the standard output of the `sklearn` library."

> "Watched the video? 🧐 Great! We can continue."

### Light humor, used sparingly

Short exclamations and the occasional emoji mark a moment of satisfaction or surprise: "Yay!", "A nice approach, right? 😃", "*That was a clever trick to simplify computations* 😅". Gradient Descent uses about six emoji in the whole notebook. That rate is about right. Humor never replaces an explanation.

## Formatting habits

- **Bold** a technical term the first time it is defined (**learning rate**, **loss function**, **iterative algorithms**). Bold is not used for emphasis otherwise.
- *Italics* for nuance and contrast words (*local* vs *global*, *naive*, *random initialization*), and for short asides.
- *Note:* asides in italics, for remarks the reader should not miss but that would break the flow of the paragraph.
- Display equations get numbers, (1), (2), …, when they are referred to later, and are referred to by number ("the mean squared error in equation (1)").
- Pseudocode is written in a LaTeX `align` block, as in Gradient Descent's algorithm box.
- Paragraphs are short, 2 to 5 sentences. Lists are numbered when the order or count matters. The text is prose: bullet lists are the exception.
- Short connecting sentences sit between code cells: "We apply gradient descent now:", "Let's plot these values:". After a result, one or two sentences say what it means: "This gives an approximation to our point of $x=1.577$."
- External links are woven into the text where they help ("You can read more about it [here](…)") and also collected in the "Useful links" section at the top, with the standard disclaimer from `src/template.ipynb`.
- American spelling. Typos and grammar mistakes are fixed, not imitated.

## Code

The code computes things. It is part of the explanation, not decoration.

- Write small functions with clear names (`gradient_descent`, `my_gradient`, `newton_raphson`) that implement the mathematics just explained. Longer functions get a short docstring with `args:` and `returns:`, as in Gradient Descent.
- Build the method by hand with numpy first. Then compare with the standard library (`scipy`, `sklearn`, `statsmodels`) and comment on the difference.
- Evolve code across the notebook when the story needs it (Gradient Descent redefines `gradient_descent` to accept vectors). Say why it changed.
- Comments are short and explain intent: `# stopping condition`, `# Second derivative of f`. Never narrate a line that is already obvious.
- Simple, but not naive: vectorize with numpy when it makes the code clearer and faster; avoid classes, configuration objects and defensive checks the topic does not need.
- Every plot has a title or labels that say what it shows. Use `np.random.default_rng(seed)` for anything random so the outputs are reproducible.
- Print results in a readable form (f-strings with sensible rounding), and interpret them in the next markdown cell.
- **Show the data before summarizing it.** Whenever we load a dataset into a pandas DataFrame, display its first rows (`df.head(10)`, 5 to 10 rows) right after loading it, and say in the text what one row is and what each column means. The reader has to *see* the shape of the data before any formula. Use `df.describe()` at least once in a chapter that works with a table, and compare it with the summaries we compute by hand (Jimmy's request on *Descriptive Statistics*).

## Real-world material

Real data and real stories are a core part of the book, not a garnish.

- Each notebook has at least one real scenario with real data: a lab measurement, a historical experiment, a public dataset. Tell the story: who measured what, why it mattered, what they concluded.
- **Three kinds of readers, three kinds of examples.** The people who use applied mathematics at work are mainly scientists, engineers and data professionals (analysts and data scientists in companies). Every **section** has examples from all three fields, and each one is recorded in `BOOK_MAP.md`:
  - **Science:** a lab, field or survey measurement (air quality, a clinical trial, a public health survey).
  - **Engineering:** a process, a machine, a calibration, a quality test.
  - **Data and business:** a question you could meet in a corporate job, on real open data: an A/B test, customer churn, sales or demand, marketing spend, operations metrics.
  Not every topic needs all three; the section as a whole does, and each topic's main thread should come from the field that fits it best.
- Pose the questions a scientist, an engineer or an analyst would ask of that data: Can we predict? How wrong will we be? Is this difference real or noise? What happens if the assumption fails?
- The main thread of a notebook is a **recent, relatable** scenario the reader could meet at work or in daily life: a public health survey, a lab acceptance test, a sensor calibration, an industrial process. Historical experiments (Gosset, Fisher, Michelson) are welcome as short history boxes that explain where an idea came from, not as the main example.
- Prefer real datasets with a story (CDC/NHANES surveys, NIST certified and engineering datasets, government open data) over anonymous toy data. Synthetic data is fine to isolate an idea, as Gradient Descent does with $x^3-3x^2+2x-1$, but the notebook should not end on toy data alone.

## Callout boxes

See `CONVENTIONS.md` for the syntax. Use them where they earn their place.

- **🧠 Learning bubble**: a short side explanation that would interrupt the main text: an intuition, a reminder, a common confusion.
- **🌍 Real world**: the story behind an application or dataset.
- **🤖 AI tip**: how to use an AI assistant to understand or verify the mathematics of the topic. A good AI tip has three parts: a concrete prompt the reader can try, what to look for in the answer, and how to check the answer with the code of the notebook (a numerical gradient, a simulation, a library result). AI tips never say "just ask the AI to do it". The point is to build understanding and the habit of verification.

## Exercises

At the end of each notebook, under `## Exercises`. A mix of conceptual questions, computations by hand, coding tasks that extend the notebook's functions, and one open exercise on real data. Every exercise must be solvable with what the notebook taught (plus stated prerequisites). No solutions are published.

## Calling things by their name

In the prose, a topic is a **chapter** ("in this chapter", "in the previous chapter", "the *Hypothesis Testing* chapter") and a top-level entry of the book is a **section**. "Notebook" is only for the file itself, when we talk about running or downloading it.

## Lessons from Jimmy's corrections

Jimmy rewrote two of our drafts by hand (`authoring/voice_samples/`: each `*.draft.md` next to its `*.jimmy.md`). The differences are small but they all point the same way: our drafts were tighter, flatter and more impersonal than he is. Read both pairs before writing. What his versions do:

1. **Wide, then narrow.** An opening places the subject in the bigger picture of applied mathematics and of the reader's problem, then narrows to the definition. "Applied Mathematics is often -if not pretty much always- accompanied by data. And in order to understand a problem […] you need first to understand the data. A first step in such understanding is very simple: describe the data." This is still starting from the subject (never from an example), just from one step further back.
2. **Asides between spaced hyphens** that add a judgement or a nuance: "a few -but very useful- numbers", "unexpected -and incorrect- conclusions". Use them, a few per notebook. They are not em dashes and the humanizer must not remove them.
3. **Say what we think.** Jimmy states opinions and beliefs in first person plural: "This is crucial in our opinion. We believe that in order to master any new subject, you need to understand and own the core definitions…". A notebook should have a few of these, where we really have a view (why a summary matters, when we would not trust a method).
4. **Tell the reader how the chapter works.** "In every chapter we will use a main example with real world data to guide our explanations." "Picture this scenario:". Short signposts that set up what comes next are welcome; they are not filler.
5. **Connected reasoning over clipped sentences.** His sentences carry their logic with connectives ("And", "But", "For example,", "With all this in mind", "Therefore"). Do not chop a line of reasoning into short punchy sentences, and do not end paragraphs on dramatic one-liners ("Even worse, … and nothing in the data will tell us.").
6. **Warmth.** A welcome and a sign-off where they fit ("Welcome to this learning journey!", "We hope you enjoy!"), exclamation marks now and then, a "(?)" of self-irony. No epigraphs or quotes from famous people as openers.
7. **Say why a lesson matters.** When something is a key point, say so plainly ("which is an important lesson we want to convey in this chapter"), and give it its own short paragraph.
8. **Clarifying repetition is fine.** A second, more specific version of a question ("What is the correct measure to use to answer a specific question on our data?") helps the reader. Do not cut it as redundancy.
9. **Point to outside reading we agree with**, with a link and one line on why ("This article resonates with our opinion on that and we recommend you read it!").
10. **Applications are applied.** Everything under `## Applications and examples` answers a concrete question someone at work would ask, on real data or a real-world setting, and ends in a decision or a number they would use. A derivation, an approximation law, a generalization of a theorem or a "what if the assumption changes" analysis is theory, even when it uses real data: it goes under `## Let's review the theory`. (Jimmy moved "The square-root law" to the theory and replaced "What if birthdays are not equally likely?" with a business example in *Basic Probability Rules*.)
11. **Look at the data first.** Display the first rows of every dataset as soon as it is loaded, with a word on why: we want to see the shape of the data, its columns, units and types, before computing anything (see "Code").

**Learn the habits, not the phrases.** Jimmy's exact words ("an important lesson we want to convey in this chapter", "Picture this scenario", "in our opinion") turn into tics when repeated. Use each exact phrasing at most once per chapter and vary the rest, and keep the habits moderate: a chapter with an aside or an opinion in every paragraph reads as a parody.

These lessons win over the humanizer's statistics. If the scanner flags one of these habits, keep it.

## Humanizer

Every notebook goes through the humanizer skill (`.claude/skills/humanizer`), adapted to notebooks by `authoring/tools/humanize_notebook.py`. It measures the "AI accent" of the prose (0 to 100) and compares its rhythm with Jimmy's voice, measured on the Gradient Descent notebook (`authoring/humanizer/jimmy_voice.json`). Gradient Descent itself scores 6 (Clean); Jimmy's corrections in `authoring/voice_samples/` score 16 and 33.

- **Target:** at most 25 after the humanizer step; the checker fails above 35. Jimmy's own corrected texts score 16 and 33 (his habits, such as asides, exclamations and opinions, register as "accent"), so a lower score is not a goal in itself. The voice profile now includes those corrections. No differences from it.
- **What it usually finds in our drafts:** paragraphs longer than Jimmy's (he averages about 38 words), semicolons and em dashes (he uses none), reflexive lists of three, bullets with bold labels where prose would do, runs of sentences that start the same way, and too few contractions.
- **Book exceptions:** bold on a first definition and a few emoji are part of the style and are not counted. Technical terms that the skill lists as stock words ("robust", "significant", "leverage" in regression) are fine in their technical sense.
- **Do not flatten the voice.** The humanizer removes the AI accent; it must not remove connectives, hyphen asides, stated opinions, signposts or clarifying repetition (see "Lessons from Jimmy's corrections"). Splitting long paragraphs is fine; turning connected reasoning into short punchy sentences is not.
- **Register:** humanizing is not casualizing. The book stays academic: no slang, no forced informality, no fake typos.
- **The score is a guide, not a verdict.** A low score does not prove a text reads well, and a hit is a prompt to look, not an order. Gradient Descent's own "landscape" is literal.

## Banned patterns

These make text sound machine-written. Reviewers flag every occurrence.

- Punctuation: semicolons and em dashes in prose (Jimmy uses neither). Spaced-hyphen asides ("a few -but very useful- numbers") are Jimmy's and are allowed.
- Words and phrases: "delve", "dive into", "let's dive in", "it's important to note", "it's worth noting", "In conclusion", "In summary", "landscape", "realm", "tapestry", "crucial role", "plays a vital role", "seamless", "leverage" (as a verb for ideas; the regression term is fine), "robust" (unless it is the statistical term), "navigate the complexities", "unlock", "empower", "a testament to", "whether you're a … or a …".
- Structures:
  - Three adjectives or three clauses in a row just for rhythm ("clear, concise, and powerful").
  - A paragraph that restates the previous paragraph.
  - A section that ends with a summary of itself.
  - Bullet lists where prose would do; bold labels at the start of every bullet.
  - Chains of em dashes.
  - Hedging every claim ("can potentially help to").
  - Rhetorical "Not only X, but also Y" constructions.
  - Aphoristic closers: paragraphs or plot titles that end on a balanced "X, not Y" contrast or a quotable one-liner ("stable, not correct", "a question, not a verdict", "the price of precision"). One or two in a notebook can land; a habit of them reads as a formula.
  - Opening a notebook, a section page or a subsection with an example, a scene or a story instead of the subject itself.
- Generic examples with no story ("Consider a dataset of values").
