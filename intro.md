# Applied Math with Python

```{epigraph}
Mathematics is the art of giving the same name to different things.

-- Henri Poincaré
```

A cheap air quality sensor on your neighbour's balcony. A vaccine trial with 44,000 volunteers. A machine shop deciding which of three machines to replace. A national health survey that speaks for 243 million people after measuring a few thousand of them. They look like completely different problems, but underneath they are the same handful of mathematical ideas, and with a few lines of Python you can compute them yourself. 🐍

That is what this book is about. **Applied Math with Python** is a guide to the main fields of applied mathematics, from statistics and probability to optimization, numerical methods, differential equations and machine learning, where every idea is **explained**, **computed** and **put to work on real data**.

## Why we wrote this book

We are applied mathematicians who love using Python as a tool to solve applied math problems. Over the years we kept running into the same gap: there are wonderful mathematics textbooks, and there are wonderful programming tutorials, but it is hard to find one place that covers applied mathematics *comprehensively* and also shows you, with code and real examples, how to use it. So we decided to write it.

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} 📐 The mathematics
Clear explanations of *why* things work: definitions, theorems and derivations when they matter, with their hypotheses stated, and the intuition behind the formulas that look strange.
:::

:::{grid-item-card} 💻 The computation
Small, readable Python functions that compute each method by hand, then a comparison with `numpy`, `scipy`, `scikit-learn` or `statsmodels`, and an honest explanation of any difference.
:::

:::{grid-item-card} 🌍 The real world
Every topic is built around real data and a real question: can we predict, how wrong will we be, is this difference real or just noise, and what happens when the assumptions fail?
:::
::::

## Learning mathematics in the age of AI

Let's be honest: today almost anyone can get a foot into a field that requires mathematics with the help of AI, and more and more often it is the AI itself that applies the mathematics and hands us an answer. That is wonderful, but it is of little use if we do not understand what the concepts, techniques and objects of applied mathematics are *for*, when they apply, and when they break.

This book wants to make you an expert, or at least give you the tools to become one. Along the way you will find **🤖 AI tip** boxes that suggest a concrete prompt to try with your favourite assistant, what to look for in its answer, and, most importantly, how to **check** that answer with the code in the notebook. AI is a great colleague. Our job is to teach you enough to know when it is wrong. 😉

## How to read this book

Each topic is a notebook that you can read on this site or download and run. Inside you will find:

- **🧠 Learning bubbles**: short side explanations, intuitions and reminders.
- **🌍 Real world** boxes: the stories behind the data and the applications.
- **📜 History boxes**: where the ideas came from, and the people who had them.
- **🤖 AI tips**: how to use AI tools to understand and verify the mathematics.
- **✍️ Exercises**: at the end of each topic, from pen-and-paper questions to open problems on real data.

We assume some calculus, linear algebra and basic Python. Whenever we use a prerequisite we recall it briefly, so you can keep reading without hunting for another book. Topics within a section are meant to be read in order; sections can be read in any order that suits your interests.

## A taste of what's inside

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Can you trust a $250 sensor?
:img-top: _static/statistics/descriptive_camp_fire_smoke_sacramento_2018.jpg
:link: src/statistics/descriptive_statistics
:link-type: doc
:class-card: teaser-card

Descriptive statistics with a low-cost air quality sensor, an EPA reference monitor and the smoke of the 2018 Camp Fire.
:::

:::{grid-item-card} Is 8 against 162 just luck?
:img-top: _static/statistics/hypothesis_testing_first_covid_vaccine_vial.jpg
:link: src/statistics/hypothesis_testing
:link-type: doc
:class-card: teaser-card

Hypothesis testing with the 2020 COVID-19 vaccine trial, and the strange case of births on Friday the 13th.
:::

:::{grid-item-card} Which machine should go?
:img-top: _static/statistics/anova_cnc_swiss_screw_machine.jpg
:link: src/statistics/anova
:link-type: doc
:class-card: teaser-card

Analysis of variance on the factory floor, and one of the most common mistakes in experimental work.
:::
::::

## About the authors

We are both trained mathematicians who work as data science and data engineering professionals. We wrote this book for the kind of reader we were (and still are): curious, practical, and happy to see a theorem as long as it helps solve a real problem.

::::{grid} 1 1 2 2
:gutter: 4

:::{grid-item-card} Jimmy Calvo-Monge
:img-top: _static/authors/jimmy_calvo_monge.jpg
:link: https://www.linkedin.com/in/jimmy-calvo-monge-367636208
:text-align: center
:class-card: author-card

Mathematician, professor and data professional.
:::

:::{grid-item-card} Michael Abarca
:img-top: _static/authors/michael_abarca.jpg
:link: https://www.linkedin.com/in/michael-abarca
:text-align: center
:class-card: author-card

Mathematician and data professional.
:::
::::

We hope you enjoy the journey as much as we enjoy writing it. Suggestions, comments, corrections, or perhaps gifts (?) are always welcome: open an [issue](https://github.com/JimmyCalvoMonge/appmathpython/issues) and tell us.

*San José, Costa Rica.*

## Table of Contents

```{tableofcontents}
```
