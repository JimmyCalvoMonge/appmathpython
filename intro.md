# Applied Math with Python

Welcome to this learning journey! It seems you are interested in two main topics: applied mathematics and Python. If that's the case then this -we hope- is the place where you can find what you are looking for. **Applied Math with Python** is a guide to the main fields of applied mathematics, from statistics and probability to optimization, numerical methods, differential equations and machine learning, where every idea is **explained**, **computed** and **put to work on real data**, with Python as the main computational tool. 🐍

## Why we wrote this book

We are two applied mathematicians who love using Python as a tool to solve applied math problems. Over the years we have studied and used (in our work and research) many wonderful mathematics textbooks, and many wonderful programming tutorials. We have found that not a lot of resources combine the two, and it is not often that you can find one place that covers applied mathematics *comprehensively* and also shows you, with code and multiple examples, how to use it on problems inspired by real science, engineering and data analysis. With all this in mind we decided to embark on the journey of writing this book, so that it can serve as a knowledge base for all the practitioners interested in strengthening their skills in these very useful subjects.

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} 📐 The mathematics
Clear explanations of *why* things work: definitions, theorems and derivations when they matter, with their hypotheses stated, and the intuition behind the formulas that look strange. This is crucial in our opinion. We believe that to master any new subject you need to understand and own its core definitions and inner workings: only like that can you truly understand the nature of what you are learning. This becomes even more important in the age of AI, as we explain below.
:::

:::{grid-item-card} 💻 The computation
Small, readable Python functions that compute each method by hand, then a comparison with `numpy`, `scipy`, `scikit-learn` or `statsmodels`, and an honest explanation of any difference. Our code is simple and straight to the point. Where the code gets more complex, we build it progressively and in a modular fashion.
:::

:::{grid-item-card} 🌍 The real world
Every topic is built around real data and real questions that professionals find in their work: data analysis, making predictions, modeling real world phenomena, understanding how systems interact with each other and hot they behave and much more. Who uses applied mathematics in their daily work you may think? Surprisingly many people, mainly scientists, engineers and data professionals, where directly or indirectly these math concepts play a key role in their daily problems and challenges. So we look for meaningful examples for each path: some interesting from a scientific point of view, some from engineering, and some you may perfectly well find in your real (corporate?) job.
:::
::::

## Learning mathematics in the age of AI

Let's be honest: today almost anyone can get a foot into a field that requires mathematics with the help of AI, and more and more often it is the AI itself that applies the mathematics and hands us an answer. That is wonderful, but in our opinion (as in the rest of the hard sciences and other disciplines) it is of little use, and possibly dangerously misleading, if we do not understand what the concepts, techniques and objects of applied mathematics are *for*, when they apply, and when they break.

Someone who masters applied math and coding, and directs an AI to work with these concepts on real-world problems, can do much more. AI, in our opinion, forces us to gain expertise in the subjects we work in: it pushes us to think more critically and to master the context in which we use it. [This article](https://ericbrown.com/trust-but-verify-the-need-for-critical-thinking-with-ai/) resonates with our view, and we recommend you read it!

Even if you don't read the whole book and just want to use it as *context* for your AI coding sessions, that's fine! Another goal of ours is to create easy to follow, human-readable, comprehensive and verified content that can be used by humans and AI agents alike!

This book wants to make you an expert, or at least give you the tools to become one. Along the way you will find **🤖 AI tip** boxes that suggest a concrete prompt to try with your favourite assistant, what to look for in its answer, and, most importantly, how to **check** that answer with the code in the notebook. AI is a great colleague. Our job is to teach you enough to know when it may be wrong. 😉

## What you will find inside

The book has five parts. We ordered them so that each one leans on what came before, from the language of chance all the way to problems in biology, physics and finance. Under each part you will find the links to its sections and chapters.

### Part 1: Uncertainty and data

Almost nothing in real life comes with certainty: measurements are noisy, customers change their minds and prices move. Here we learn to work with that, instead of pretending it is not there. We start with the rules of **probability** and use them to describe data, test ideas and make predictions with **statistics**, both classical and **Bayesian**. Then we let time enter the picture with **time series** and **stochastic processes**. By the end you should be able to look at a dataset and say what it tells you, and also how sure you are about it.

<!-- contents of part 1 -->
- **General Probability**: [Basic Probability Rules](src/01.Probability/basic_probability_rules.ipynb) · [Conditional Probability](src/01.Probability/conditional_probability.ipynb) · [Random Variables](src/01.Probability/random_variables.ipynb) · [Probability Distributions](src/01.Probability/probability_distributions.ipynb) · [Law of Large Numbers and the Central Limit Theorem](src/01.Probability/limit_theorems.ipynb)
- **General Statistics**: [Descriptive Statistics](src/02.Statistics/descriptive_statistics.ipynb) · [Inferential Statistics](src/02.Statistics/inferential_statistics.ipynb) · [Hypothesis Testing](src/02.Statistics/hypothesis_testing.ipynb) · [Analysis of Variance](src/02.Statistics/anova.ipynb) · [Correlation and Regression](src/02.Statistics/correlation_and_regression.ipynb)
- **Non-Parametric Statistics**: [Resampling Methods](src/03.Non_Parametric_Statistics/resampling_methods.ipynb) · [Rank-Based Tests](src/03.Non_Parametric_Statistics/rank_based_tests.ipynb) · [Comparing Distributions](src/03.Non_Parametric_Statistics/comparing_distributions.ipynb) · [Kernel Density Estimation](src/03.Non_Parametric_Statistics/kernel_density_estimation.ipynb) · [Multivariate Density Estimation](src/03.Non_Parametric_Statistics/multivariate_density_estimation.ipynb) · [Kernel Regression](src/03.Non_Parametric_Statistics/kernel_regression.ipynb)
- **Bayesian Analysis**: [Bayes' Theorem as Inference](src/04.Bayesian_Analysis/bayes_theorem_inference.ipynb) · [Priors and Posteriors](src/04.Bayesian_Analysis/priors_and_posteriors.ipynb) · [Conjugate Priors](src/04.Bayesian_Analysis/conjugate_priors.ipynb) · [Markov Chain Monte Carlo](src/04.Bayesian_Analysis/markov_chain_monte_carlo.ipynb) · [Bayesian Model Selection](src/04.Bayesian_Analysis/bayesian_model_selection.ipynb)
- **Time Series Analysis**: [Stationarity and Trends](src/05.Time_Series/stationarity_and_trends.ipynb) · [Autoregressive Models](src/05.Time_Series/autoregressive_models.ipynb) · [Moving Average Models and ARIMA](src/05.Time_Series/arima_models.ipynb) · [Seasonal Decomposition](src/05.Time_Series/seasonal_decomposition.ipynb) · [Forecasting Techniques](src/05.Time_Series/forecasting.ipynb) · [Introduction to Quantitative Finance](src/05.Time_Series/intro_quantitative_finance.ipynb)
- **[Stochastic Processes](src/06.Stochastic_Processes/sample_notebook.ipynb)**
<!-- end of part 1 -->

### Part 2: Computing with mathematics

Here we leave chance aside for a while and get our hands on heavy calculations. Many equations that matter in practice can't be solved with pen and paper, so we teach the computer to solve them, and we learn when to trust its answer (it does make mistakes!). We go from **numerical methods** and **linear algebra** to **differential equations** and **Fourier analysis**. Then we use all of it for **mathematical modeling**: taking something from the physical world, like heat moving along a metal bar, and turning it into equations we can solve and compare with reality. And when the calculation gets too big for a simple script, **scientific computing** shows us how to keep going.

<!-- contents of part 2 -->
- **[General Numerical Methods](src/07.Numerical_Methods/sample_notebook.ipynb)**
- **[Numerical Linear Algebra](src/08.Numerical_Linear_Algebra/sample_notebook.ipynb)**
- **[Ordinary Differential Equations](src/09.ODEs/sample_notebook.ipynb)**
- **[Fourier Analysis](src/10.Fourier_Analysis/sample_notebook.ipynb)**
- **[Partial Differential Equations](src/11.PDEs/sample_notebook.ipynb)**
- **[Mathematical Modeling](src/12.Mathematical_Modeling/sample_notebook.ipynb)**
- **[Scientific Computing](src/13.Scientific_Computing/sample_notebook.ipynb)**
<!-- end of part 2 -->

### Part 3: Learning from data

What if we don't know the equation, but we have plenty of examples? Then we can let the computer learn the pattern from them. This is the world of **machine learning**, and we enter it slowly, with models that predict a number or a category and methods that find groups nobody labeled. From there we build up to **deep learning**, **language models** and **generative AI**. If you have ever wondered what is really going on inside the AI tools you use every day, this part is for you. 🤖

<!-- contents of part 3 -->
- **[Regression Models in Machine Learning](src/14.Regression_ML/sample_notebook.ipynb)**
- **[Classification Models in Machine Learning](src/15.Classification_ML/sample_notebook.ipynb)**
- **[Clustering Theory](src/16.Clustering/sample_notebook.ipynb)**
- **[Dimensionality Reduction Techniques](src/17.Dimensionality_Reduction/sample_notebook.ipynb)**
- **[Deep Learning](src/18.Deep_Learning/sample_notebook.ipynb)**
- **[Natural Language Processing](src/19.NLP/sample_notebook.ipynb)**
- **[Generative Artificial Intelligence](src/20.Generative_AI/sample_notebook.ipynb)**
<!-- end of part 3 -->

### Part 4: Decisions and networks

Knowing what will probably happen is useful, but at some point somebody has to decide what to do. How should a company plan its deliveries? What is the best move when your rival is also thinking about theirs? In this part we look for the best choice with **optimization**, **operations research** and **game theory**, and we study how things connect and communicate with **graph theory** and **information theory**. We close with **reinforcement learning**, where a program learns to make good decisions by trying, failing and trying again -pretty much like the rest of us-.

<!-- contents of part 4 -->
- **[Optimization](src/21.Optimization/sample_notebook.ipynb)**: [Linear Programming](src/21.Optimization/linear_programming.ipynb) · [Gradient Descent](src/21.Optimization/gradient_descent.ipynb)
- **[Graph Theory and Network Analysis](src/22.Graph_Theory/sample_notebook.ipynb)**
- **[Information Theory](src/23.Information_Theory/sample_notebook.ipynb)**
- **[Operations Research](src/24.Operations_Research/sample_notebook.ipynb)**
- **[Game Theory](src/25.Game_Theory/sample_notebook.ipynb)**
- **[Reinforcement Learning](src/26.Reinforcement_Learning/sample_notebook.ipynb)**
<!-- end of part 4 -->

### Part 5: Applications

Finally, we put everything to work. We take three fields that we find fascinating, **biology**, **physics** and **finance**, and we use the tools of the whole book on their problems: how a disease spreads, how a material behaves, how much risk an investment carries. Real problems rarely tell you which chapter they belong to, and in our opinion learning to choose the right tool is the best part of the job.

<!-- contents of part 5 -->
- **[Applications to Biology and Epidemiology](src/27.Applications_Biology/sample_notebook.ipynb)**
- **[Applications to Material Science and Physics](src/28.Applications_Physics/sample_notebook.ipynb)**
- **[Applications to Finance](src/29.Applications_Finance/sample_notebook.ipynb)**
<!-- end of part 5 -->

## How to read this book

Each topic is a notebook that you can read on this site or download and run. Inside you will find:

- **🧠 Learning bubbles**: short side explanations, intuitions and reminders.
- **🌍 Real world** boxes: the stories behind the data and the applications.
- **📜 History boxes**: where the ideas came from, and the people who had them.
- **🤖 AI tips**: how to use AI tools to understand and verify the mathematics.
- **✍️ Exercises**: at the end of each topic, from pen-and-paper questions to open problems on real data.

We assume some calculus, linear algebra and basic Python. Whenever we use a prerequisite we recall it briefly, so you can keep reading without hunting for another book. Topics within a section are meant to be read in order; sections can be read in any order that suits your interests.

## About the authors

We are both trained mathematicians who work as data science and data engineering professionals. We wrote this book for the kind of reader we were (and still are): curious, practical, and happy to see a theorem as long as it helps solve a real problem. We hope you enjoy!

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
