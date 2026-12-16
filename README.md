# Applied Mathematics with Python 🐍

**An open book on applied mathematics, where every idea is explained, computed in Python, and put to work on real data.**

📖 Read it online: [jimmycalvomonge.github.io/appmathpython](https://jimmycalvomonge.github.io/appmathpython/intro.html)

Authors:

- [Jimmy Calvo-Monge](https://www.linkedin.com/in/jimmy-calvo-monge-367636208)
- [Michael Abarca](https://www.linkedin.com/in/michael-abarca)

---

## Why this book exists

We are applied mathematicians who love using Python as a tool to solve applied math problems. Over the years we noticed a gap. There are excellent mathematics textbooks, and there are excellent programming tutorials, but it is hard to find one place that covers the general fields of applied mathematics *comprehensively* and also gives the reader the means to apply each idea with code, numerous examples and real-world applications. This book is our attempt to fill that gap.

Each topic aims to give you three things at once:

1. **The mathematics**, explained clearly and with enough detail that you understand *why* it works, not only how to use it. Definitions, theorems and derivations are there when they matter, with their hypotheses stated.
2. **The computation**, in Python. We write small, readable functions that compute the method by hand, then compare the result with standard libraries (`numpy`, `scipy`, `scikit-learn`, `statsmodels`) and explain any difference.
3. **The real world.** Every topic is built around a real scenario with real data: a sensor calibration, a public health survey, a clinical trial, an industrial experiment. You will see the questions an engineer or a scientist would actually ask: Can we predict? How wrong will we be? Is this difference real, or just noise? What happens when the assumptions fail?

## Who it is for

Science and engineering professionals and students who want to learn applied mathematics properly and use it in the real world. You do not need to be a mathematician, but you should not be afraid of a theorem, a derivation or a matrix. We assume some calculus, linear algebra and basic programming, and we recall prerequisites briefly whenever we use them.

## Learning mathematics in the age of AI

These days AI lets almost anyone get a foot in the door of a field that requires mathematics. More and more often, it is the AI itself that applies the mathematics to real problems and produces an answer. That is of little use if the person reading the answer does not understand what the concepts, techniques and objects of applied mathematics are for, when they apply, and when they break.

That is the idea behind this book: to help readers become experts in the subject, or at least to give them the tools to get there. AI is a great colleague, and this book aims to teach you enough to know when it is wrong.

Throughout the book you will find **🤖 AI tip** boxes. Each one suggests a concrete prompt to try with an AI assistant, what to look for in its answer, and how to *check* that answer with the code in the notebook: a numerical derivative, a simulation, or a library result. The goal is never "let the AI do it". The goal is to use AI to deepen your understanding, and to build the habit of verification.

## How we write

We take clear explanations seriously. The aim is that a reader who goes through a topic end to end is left with few questions: concise, but detailed where detail is needed, and enjoyable to read. Applied mathematics is a hard subject, and we want people to have fun with it.

In practice, that means each notebook:

- opens with *why you should care* before any formal definition;
- builds the idea step by step, often starting from the "textbook" approach and then showing the cleverer one;
- uses an analogy or a story where it helps the idea land;
- shows the method **failing** (a learning rate that is too large, an assumption that does not hold) because that is when you really understand it;
- is honest when our results disagree with a library or a published value, and explains why;
- has **🧠 Learning bubbles** for side explanations, **🌍 Real world** boxes for the stories behind the data, short history boxes on where the ideas came from, and **exercises** at the end.

The reference for the book's voice is the [Gradient Descent](src/21.Optimization/gradient_descent.ipynb) notebook, written by Jimmy as a professor explaining things to his students.

## What is inside

The book is organized in sections, each made of topic notebooks:

| Part | Sections |
|---|---|
| I. Uncertainty and data | General Probability · General Statistics · Non-Parametric Statistics · Bayesian Analysis · Time Series Analysis · Stochastic Processes |
| II. Computing with mathematics | General Numerical Methods · Numerical Linear Algebra · Ordinary Differential Equations · Fourier Analysis · Partial Differential Equations · Mathematical Modeling · Scientific Computing |
| III. Learning from data | Regression · Classification · Clustering · Dimensionality Reduction · Deep Learning · Natural Language Processing · Generative AI |
| IV. Decisions and networks | Optimization · Graph Theory and Network Analysis · Information Theory · Operations Research · Game Theory · Reinforcement Learning |
| V. Applications | Biology and Epidemiology · Material Science and Physics · Finance |

**Status:** the book is being written section by section. General Probability, General Statistics, Bayesian Analysis and Time Series Analysis are written. For example, **General Statistics** has:

- **Descriptive Statistics**: a $250 air-quality sensor next to an EPA reference monitor
- **Inferential Statistics**: how the CDC knows the average height of US adults, and how a lab accepts a batch of ceramic parts
- **Hypothesis Testing**: the 2020 COVID-19 vaccine trial, births on Friday the 13th, and real online A/B tests from ASOS
- **Analysis of Variance**: which of three machines a shop should replace
- **Correlation and Regression**: calibrating an ozone monitor against a national standard

**Gradient Descent** is also written. The other sections still contain placeholder material and will be replaced as we go.

## Repository layout

```
├── intro.md, _toc.yml, _config.yml   # Jupyter Book configuration and front page
├── src/<section>/                    # one folder per section
│   ├── index.md                      # section landing page
│   ├── <topic>.ipynb                 # one notebook per topic, stored with outputs
│   └── data/                         # datasets used by the section, with DATA_SOURCES.md
├── _static/<section>/                # images (public domain or Creative Commons, credited in place)
├── authoring/                        # style guide, conventions, notation and plan for writing the book
└── requirements*.txt                 # build and authoring environments
```

Every dataset is real and openly licensed or in the public domain. Its origin, license and column meanings are recorded in the section's `data/DATA_SOURCES.md`.

## Reading and running the book locally

Create the authoring environment once:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-authoring.txt
```

```bash
.venv/bin/python -m ipykernel install --user --name appmath --display-name "Python (appmath)"
```

Then use `book.py`:

```bash
python3 book.py serve
```

builds the book and opens it in your browser exactly as the website shows it (only changed pages are rebuilt; add `--clean` to rebuild everything). Notebooks are stored with their outputs, so this runs no code.

```bash
python3 book.py lab
```

opens the notebooks in JupyterLab, where you can run and edit them with the `Python (appmath)` kernel. `python3 book.py build` only builds the HTML into `_build/html`.

The site is deployed to GitHub Pages automatically on every push to `main` (see `.github/workflows/`).

## Feedback

Suggestions, corrections and comments are very welcome: please open an [issue](https://github.com/JimmyCalvoMonge/appmathpython/issues). Gifts are also accepted (?).

San José, Costa Rica.
