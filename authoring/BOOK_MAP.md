# Book map

The outline of the book: sections in reading order, the topics (one notebook each) of every section, what each topic owns, and how topics refer to each other. A concept is taught in exactly one topic and cross-referenced everywhere else. Each real-world story and dataset belongs to one topic.

The first sections are detailed (scope, prerequisites, candidate stories and data). Later sections list their topics and ownership rules. Each gets the same level of detail before its writing starts, and that detail is approved together with the section.

Candidate stories and datasets are leads for the researcher. They are verified (facts, numbers, license) before use, and replaced if they do not hold up.

---

# Part I. Uncertainty and data

Probability first, then three ways to do inference (classical, non-parametric, Bayesian), then randomness over time.

## 1. General Probability (`src/01.Probability/`)

**Fields covered**: science (screening tests, US births, Central Park weather, the NIST heat flow meter), engineering (Backblaze drive redundancy and failures, tolerance stack-up, acceptance sampling), data and business (random order codes, fraud alerts, life insurance pricing, NYC 311 requests, storm losses for an insurer).


### 1.1 Basic Probability Rules (`basic_probability_rules.ipynb`)
- **Owns:** sample spaces and events, axioms, complement and inclusion–exclusion, counting (permutations, combinations), equally likely outcomes, simulation as a way to check a calculation.
- **Story and data:** main thread from data and engineering: collisions of random IDs (short order codes, coupon codes, hash values): how long can a code be before two customers get the same one? The birthday problem, solved by counting and checked by simulation. Reliability of a system with redundant parts (complement rule, inclusion–exclusion) as a second, engineering application. The Chevalier de Méré's dice problem and the 1654 Pascal–Fermat letters as a history box.

### 1.2 Conditional Probability (`conditional_probability.ipynb`)
- **Owns:** conditional probability, multiplication rule, independence, law of total probability, Bayes' formula as a rule for updating (the inference framework is owned by Bayesian Analysis).
- **Story and data:** main thread from science: medical screening tests and the base-rate fallacy, with real published sensitivity, specificity and prevalence figures (e.g. mammography or a COVID antigen test). A data and business application: fraud or spam alerts, where a 99% accurate model still raises mostly false alarms on rare events. History boxes: the Sally Clark case and the false independence assumption behind the "1 in 73 million" figure; Monty Hall, checked by simulation.

### 1.3 Random Variables (`random_variables.ipynb`)
- **Owns:** discrete and continuous random variables, PMF, PDF, CDF, expectation, variance, functions of random variables, joint distributions, covariance, independence of random variables.
- **Story and data:** main thread from data and business: pricing an insurance policy or a product warranty from expected cost and its variance (real published claim frequencies or failure rates). Joint distributions and covariance on a real two-variable example. The St. Petersburg paradox as a history box (a game with infinite expected value that nobody would pay much to play).

### 1.4 Probability Distributions (`probability_distributions.ipynb`)
- **Owns:** Bernoulli, binomial, geometric, Poisson, uniform, exponential, normal, and a pointer to gamma and beta (owned by Bayesian Analysis); how each one arises from a mechanism; fitting a distribution to data and checking the fit.
- **Story and data:** recent real data for each mechanism: arrivals per hour at a call center, website or 311 service (Poisson, data and business); time between failures of hard drives or machines, e.g. Backblaze drive data (exponential, engineering); defective parts in quality-control samples (binomial, engineering); a measurement error that is close to normal (science). Fit each and check the fit. Bortkiewicz's 1898 horse-kick data as a history box.

### 1.5 Law of Large Numbers and the Central Limit Theorem (`limit_theorems.ipynb`)
- **Owns:** weak law of large numbers, Monte Carlo estimation and its error, the Central Limit Theorem, when the CLT fails (heavy tails, Cauchy).
- **Story and data:** main thread from data and business: why insurers and casinos can count on the law of large numbers, and a Monte Carlo risk estimate (e.g. total claims or demand over a year) with its error shrinking like $1/\sqrt{n}$. The CLT on real skewed data (e.g. the simulated delivery times or real purchase amounts): sample means turn normal even when the data are not. When the CLT fails: heavy-tailed losses. History boxes: John Kerrich's 10,000 coin tosses while interned during World War II, Buffon's needle, the Galton board.

## 2. General Statistics (`src/02.Statistics/`)

**Fields covered** (see "Three kinds of readers" in the style guide): science (air quality, NHANES, the vaccine trial, births), engineering (ceramic strength, screw machines, ozone calibration), data and business (ASOS online A/B tests in Hypothesis Testing).

Comes right after General Probability. Each topic still recalls the probability it uses in a learning bubble, so a reader can start here, and points back to General Probability for the full treatment.

### 2.1 Descriptive Statistics (`descriptive_statistics.ipynb`)
- **Owns:** mean, median, mode, variance and standard deviation (with $n-1$, and why), quantiles and IQR, outliers, histograms and bin width, box plots, robust vs non-robust summaries.
- **Story and data:** a $250 PurpleAir PM2.5 sensor next to an EPA reference monitor (Winston-Salem, NC; Barkjohn et al. 2021, public domain): every summary agrees the sensor reads high, and robust summaries cannot fix a shared bias. Real outliers from wildfire smoke (Camp Fire, Fairbanks), EPA's channel A/B outlier rule, the regulator's 98th-percentile rule. Simulated online-store delivery times as the bimodal example (in-stock orders ~2 days vs back-orders ~12 days, mean ~4 days describes no order; box plot calls the back-orders outliers; split by the back-order flag, pointer to Clustering); Michelson as a history box.
- **Questions for the reader:** Which summary would you report? What does one bad run do to the mean and to the median?

### 2.2 Inferential Statistics (`inferential_statistics.ipynb`)
- **Prerequisites:** 2.1; random variables, normal distribution, Central Limit Theorem (recalled in a bubble, owned by 1.5).
- **Owns:** population vs sample, sampling distributions, standard error, point estimation (bias, variance, consistency), confidence intervals (z and t), the t-distribution, bootstrap intervals only as a pointer to Non-Parametric Statistics.
- **Story and data:** main thread on NHANES (CDC National Health and Nutrition Examination Survey, recent cycle, public domain): how does the CDC know the average height or blood pressure of US adults, and how sure are they? Our own t-interval against the CDC's published estimate. NHANES adult heights also serve as the known population for replaying Gosset's 1908 experiment (shuffle into samples of 4). A second, shorter application from an engineering lab: certifying a batch from a handful of strength test specimens (NIST public-domain data). Gosset at Guinness appears as a short history box (why small samples needed the t-distribution); Cavendish at most as a brief historical aside.
- **Simulation:** repeated sampling to show that "95%" is a property of the procedure, not of one interval.

### 2.3 Hypothesis Testing (`hypothesis_testing.ipynb`)
- **Prerequisites:** 2.2.
- **Owns:** null and alternative hypotheses, test statistics, p-values, significance level, type I and II errors, power and sample size, one- and two-sample and paired t-tests, chi-square tests of independence and goodness of fit, multiple testing.
- **Story and data:** the 2020 Pfizer–BioNTech vaccine trial (2×2 test, exact efficacy interval, the protocol's power and sample size, interim looks as multiple testing). US births and the calendar: day-of-week goodness of fit, weekend × delivery method independence, effect size at huge n, Friday the 13th as a paired design. History boxes: the lady tasting tea, Student's sleep data, Mendel, Salk, the dead salmon.
- **Power:** as a function of sample size and effect size.

### 2.4 Analysis of Variance (`anova.ipynb`)
- **Prerequisites:** 2.3.
- **Owns:** one-way ANOVA, the F-distribution, decomposition of the sum of squares, assumptions and residual checks, post-hoc comparisons (Tukey), a short look at two-way ANOVA and interaction.
- **Story and data:** NIST/SEMATECH industrial case studies (public domain): which of three screw machines to replace (one-way ANOVA, Tukey, unequal variances); a furnace oxide-thickness study for pseudo-replication; ceramic grinding for two-way ANOVA with interaction. Fisher and Rothamsted as a history box.
- **Link:** show that one-way ANOVA is a linear regression on indicator variables (forward reference to 2.5).

### 2.5 Correlation and Regression (`correlation_and_regression.ipynb`)
- **Prerequisites:** 2.3.
- **Owns:** covariance and the Pearson correlation coefficient, Spearman correlation, correlation vs causation, simple linear regression by least squares (derived), inference on the slope and intercept, $R^2$, residual analysis, confidence vs prediction intervals, calibration curves.
- **Story and data:** a lab calibration: the NIST StRD `Norris` dataset (ozone monitor calibration, with certified regression values to compare our results against). Galton's 1886 heights and the origin of the word "regression" (regression to the mean). Anscombe's quartet: four datasets with the same correlation and the same line.
- **Questions for the reader:** If the instrument reads 300, what is the true value, and how sure are we? Where would an extrapolation fail?
- **Boundary:** multiple regression as a prediction tool, train/test evaluation, and regularization belong to Regression Models in Machine Learning. Gradient descent for regression belongs to Optimization.

## 3. Non-Parametric Statistics (`src/03.Non_Parametric_Statistics/`)

**Main reference:** Eduardo García-Portugués, *Nonparametric Statistics* (UC3M), https://egarpor.github.io/NP-UC3M/index.html. Jimmy wants this section to lean on it as much as possible. Each topic below names the parts it follows. **License: CC BY-NC-ND 4.0, so no adaptations.** We follow its choice of topics, its order and its results (mathematics is free to use), and we send the reader to the exact section for proofs and further detail. We do not copy or translate its sentences, reproduce its figures, port its R code line by line, or reuse its exercises. Every topic credits it under Useful links and in the references, and points to specific sections where the reader gains from them.

**Notation:** where `NOTATION.md` has no symbol, use the reference's (kernel $K$, bandwidth $h$, bandwidth matrix $\mathbf{H}$, $\hat f(x;h)$, $\hat m(x;p,h)$, empirical CDF $F_n$), so both can be read side by side.

**Fields covered**: finance and economics, science, engineering, and data and business, across the six topics. Each topic keeps at most two applications plus small checks, and every application ends in a decision or a number.

### 3.1 Resampling Methods (`resampling_methods.ipynb`)
- **Prerequisites:** 2.2 (sampling distribution, confidence intervals), 2.3 (p-values), 1.5 (Monte Carlo).
- **Owns:** what "non-parametric" means and what it costs, the empirical CDF as an estimate of $F$ (Glivenko–Cantelli, DKW band), the plug-in principle, the bootstrap (standard errors, percentile, basic and bootstrap-t intervals, BCa through scipy), parametric bootstrap, permutation tests and exchangeability, bootstrap against permutation, when the bootstrap fails (the maximum, heavy tails, dependent data; the block bootstrap in short).
- **Reference:** 1.6, 6.1.3, 6.2.3.
- **Story and data:** first application from finance: an interval around a one-day 99% Value at Risk, the question that *Introduction to Quantitative Finance* (5.6) leaves for this chapter (same French data, downloaded at run time). Second, from economics: the National Supported Work job-training experiment (722 men, CC BY-NC), did it raise earnings and did it pay for itself? Small check: Fisher's permutation test on Darwin's maize.

### 3.2 Rank-Based Tests (`rank_based_tests.ipynb`)
- **Prerequisites:** 3.1 (permutation tests), 2.3 (t-test), 2.4 (ANOVA), 2.5 (Spearman's correlation, which it owns).
- **Owns:** ranks and why they give distribution-free tests, sign test, Wilcoxon–Mann–Whitney (what it really tests: $P(X<Y)$, not medians), Wilcoxon signed-rank, Kruskal–Wallis, ties, Hodges–Lehmann estimate, efficiency against the t-test, Kendall's tau, tests of no concordance, distance correlation for dependence that ranks miss.
- **Reference:** 6.2.2, 6.3.
- **Story and data:** main thread from business: 2023 arrival delays LaGuardia to St. Louis, American against Southwest, where the t-test and the rank test point in opposite directions. Second, from engineering: Maryland residential electricity against temperature, a dependence that ranks miss. Known-answer check: Wilcoxon's 1945 examples.

### 3.3 Comparing Distributions (`comparing_distributions.ipynb`)
- **Prerequisites:** 3.1, 1.4 (Q-Q plots, Kolmogorov–Smirnov distance as a yardstick).
- **Owns:** goodness-of-fit tests (Kolmogorov–Smirnov, Cramér–von Mises, Anderson–Darling), why estimated parameters break their tables and the Lilliefors correction, normality tests (Shapiro–Wilk), goodness of fit by parametric bootstrap, two-sample homogeneity tests, permutation calibration, what large samples do to these tests.
- **Reference:** 6.1, 6.2.1, 6.2.3.
- **Story and data:** insurance: Danish fire losses 1980–1990, which model may price a reinsurance layer, and how a reporting threshold in the records looks like a change over time. Data and business: drift in Texas mortgage applications (HMDA) 2018, 2019 and 2023, refit the loan-size model or not?

### 3.4 Kernel Density Estimation (`kernel_density_estimation.ipynb`)
- **Prerequisites:** 2.1 (histograms), 1.3 (densities), 3.1.
- **Owns:** the histogram as an estimator and its dependence on the origin, the moving histogram, the kernel density estimator, kernels, bias and variance, MISE and AMISE, the optimal bandwidth and the $n^{-4/5}$ rate, bandwidth selection (normal reference rule, Sheather–Jones plug-in, least-squares cross-validation), boundary bias and transformations, sampling from a KDE.
- **Reference:** 2.1–2.5, Appendix A.
- **Story and data:** economics: entry-level lawyer salaries (DOL filings, FY2025), two groups and nobody at the mean, ending in a salary to budget a loan on. Second, from public health: serum cotinine in NHANES, a smoking cut-off from the valley of a log-scale density.

### 3.5 Multivariate Density Estimation (`multivariate_density_estimation.ipynb`)
- **Prerequisites:** 3.4.
- **Owns:** the multivariate KDE, bandwidth matrices, the curse of dimensionality, highest density regions, density level sets for support estimation and outlier detection, mean shift, kernel classification by Bayes' rule (a first look; Classification owns classifiers, and Clustering owns clustering).
- **Reference:** 3.1, 3.3–3.5.
- **Story and data:** science: Oregon wildfires 2010–2024, where to base five crews. Engineering: pump leaks on a hydraulic test rig (UCI), flagged cycles and false-alarm rate.

### 3.6 Kernel Regression (`kernel_regression.ipynb`)
- **Prerequisites:** 3.4, 2.5 (least squares).
- **Owns:** the regression function $m(x)=\mathbb{E}[Y\mid X=x]$, regressogram, Nadaraya–Watson, local linear and local polynomial regression, bias and variance, boundary bias, bandwidth by cross-validation, effective degrees of freedom, pointwise confidence bands, several predictors in short, local likelihood in short. Splines and regularized regression belong to Regression Models in Machine Learning.
- **Reference:** 4.1–4.4, 5.1–5.4, Appendix B.
- **Story and data:** finance leads: the US yield curve from the New York Fed's Treasury purchases of 19 March 2020. Engineering: the power curve of a wind turbine at La Haute Borne, and the energy lost while it stood still.

## 4. Bayesian Analysis (`src/04.Bayesian_Analysis/`)

**Fields covered**: finance and insurance first where a topic has a natural one (default rates, claim counts), then science, engineering and data and business. Each topic keeps at most two applications plus small checks; every application ends in a decision or a number.

Bayes' formula itself is owned by 1.2; this section owns inference on parameters. Owns the gamma and beta distributions. MCMC needs Markov chains, which Stochastic Processes (section 6, later in the book) owns: 4.4 recalls the few facts it needs in a learning bubble and points ahead. All samplers are written by hand in NumPy/SciPy (no PyMC or Stan); a closing tip may name those libraries.

### 4.1 Bayes' Theorem as Inference (`bayes_theorem_inference.ipynb`)
- **Prerequisites:** 1.2 (Bayes' formula), 1.3, 1.4, 2.2 (confidence intervals, for the contrast).
- **Owns:** the parameter as uncertain quantity, likelihood, prior, posterior and evidence, computing a posterior on a grid, posterior summaries (mean, median, MAP), credible intervals and how they differ from confidence intervals, the posterior predictive distribution, how the posterior concentrates as data grow.
- **Story and data:** main thread from finance: SBA 504 small-business loans (public domain), Indiana FY2016, 152 loans and none charged off: the frequentist estimate is 0%, and a bank cannot use that. Ends in a default rate with an upper bound and the chance of several losses in the next 150 loans. Second, short application from science: Laplace and the Paris births (1781), is the excess of boys real?

### 4.2 Priors and Posteriors (`priors_and_posteriors.ipynb`)
- **Prerequisites:** 4.1.
- **Owns:** choosing a prior (informative, weakly informative, flat, Jeffreys), prior predictive checks, sequential updating, prior sensitivity, how prior and data compromise (shrinkage), the normal model with known variance, when the prior does and does not matter.
- **Story and data:** main thread from data and business: ranking products or sellers with few ratings (a 5.0 with 3 reviews vs a 4.7 with 2,000; real public ratings data with a redistributable license), ending in a ranking. Second application: early-season batting averages and the Efron–Morris shrinkage example (1975), or another real shrinkage case. History box: Pfizer's 2020 vaccine trial and its published Beta prior (pointing to 1.x where the trial is used, without repeating it).

### 4.3 Conjugate Priors (`conjugate_priors.ipynb`)
- **Prerequisites:** 4.2.
- **Owns:** conjugacy, beta–binomial, gamma–Poisson, normal–normal (and the normal with unknown variance as a pointer), the beta and gamma distributions, posterior predictive in closed form (beta-binomial, negative binomial), credibility weighting.
- **Story and data:** main thread from insurance and finance: claim frequency with gamma–Poisson, and actuarial credibility (how much should a small fleet's own claims history move its premium?), ending in a premium. Second application from engineering: failure rates of components from few failures (e.g. NRC/INL public-domain reliability data). Thompson sampling for A/B tests as a short pointer to Reinforcement Learning.

### 4.4 Markov Chain Monte Carlo (`markov_chain_monte_carlo.ipynb`)
- **Prerequisites:** 4.3; 1.5 (Monte Carlo); Markov chains recalled in a bubble (owned by 6.1).
- **Owns:** why we need sampling (non-conjugate posteriors, the evidence integral), Metropolis and Metropolis–Hastings, Gibbs sampling, proposal tuning and acceptance rate, burn-in, trace plots, autocorrelation and effective sample size, several chains and R-hat, what can go wrong (multimodality, bad scaling).
- **Story and data:** main thread from engineering: the 1986 Challenger O-ring data, a Bayesian logistic regression fitted by a hand-written Metropolis sampler, ending in the probability of O-ring damage at 31°F with its uncertainty. Second application from finance or science, short. History box: Metropolis et al. (1953) at Los Alamos on the MANIAC.

### 4.5 Bayesian Model Selection (`bayesian_model_selection.ipynb`)
- **Prerequisites:** 4.3, 4.4.
- **Owns:** the marginal likelihood (evidence), Bayes factors and how to read them, sensitivity of Bayes factors to the prior (Lindley's paradox), BIC as an approximation, posterior predictive checks, predictive model comparison (WAIC, leave-one-out), model averaging.
- **Story and data:** main thread from insurance or finance: claim counts or default counts, Poisson vs negative binomial (is there extra variation between policyholders?), ending in which model prices the risk. Second application from science. History box: Jeffreys' scale of evidence, or the Jahn PEAR experiment and Lindley's paradox.

## 5. Time Series Analysis (`src/05.Time_Series/`)

**Priority: economics and finance.** Jimmy's direction (2026-12): in every topic the first application is from economics or finance (prices and returns, interest rates, inflation, exchange rates, official economic statistics). Science and engineering examples stay as second applications; each topic keeps at most two applications plus small checks, so adding finance means dropping the weakest one.

**Fields covered**: economics and finance first (US stock market returns, Treasury yields, CPI inflation, exchange rates, retail sales, unemployment), then engineering and data (electricity load on the Texas grid, NYC bike counts) only as later, shorter applications. **Finance leads each chapter's opening, photo and theory thread, not just its applications** (Jimmy, Dec 2026). Yule's sunspots, Box and Jenkins' airline passengers and the M competitions are history boxes.

Owns ARMA/ARIMA, forecasting and a first introduction to quantitative finance. Volatility models (GARCH), portfolios, option pricing and trading belong to Applications to Finance (section 29); 5.6 points there. Before 5.6, topics define simple and log returns in one line where they need them. Every topic loads a real series and shows its first rows; applications end in a decision or a number (STYLE_GUIDE lessons 10 and 11).

Finance data must be redistributable: US government series (Treasury, BLS, BEA, Census, Federal Reserve H.10/H.15, FRED-hosted copies of those) and the Kenneth French Data Library (market and risk-free returns). No Yahoo/Bloomberg prices, no FRED series with third-party copyright (e.g. SP500).

### 5.1 Stationarity and Trends (`stationarity_and_trends.ipynb`)
- **Prerequisites:** 2.5 (least squares), 1.3 (expectation, variance, covariance).
- **Owns:** what a time series is, time plots, trend, the autocovariance and autocorrelation functions (ACF), weak stationarity, white noise and the random walk, detrending by regression, differencing, log transforms, unit-root tests (ADF, KPSS) as tools with their hypotheses stated, spurious regression.
- **Story and data:** opening: the 1974 WIN button and Ford's inflation speech. Theory thread: the log CPI (trend) and its difference, inflation (ADF/KPSS), ending in a five-year wage-contract decision for 2030 with its spread. Spurious regression: e-commerce share vs the log market index. Applications: a century of US stock prices (French data), then the e-commerce share. No CO₂.

### 5.2 Autoregressive Models (`autoregressive_models.ipynb`)
- **Prerequisites:** 5.1.
- **Owns:** AR(1) and AR(p), the stationarity condition, the ACF and PACF of an AR process, fitting by least squares and Yule–Walker, choosing p (PACF, AIC), residual checks (Ljung–Box), one-step prediction.
- **Story and data:** **first application (economics):** monthly US CPI inflation (BLS): how persistent is inflation, and what does an AR model forecast for next month and its half-life? A short finance check: are daily stock market returns predictable from yesterday's (near-zero autocorrelation, the efficient-markets idea, pointing to 5.6). Second application: ERCOT daily demand (engineering). Weekly unemployment claims may be kept only if short. Yule's 1927 sunspot model as a history box.

### 5.3 Moving Average Models and ARIMA (`arima_models.ipynb`)
- **Prerequisites:** 5.2.
- **Owns:** MA(q) and its ACF, invertibility, ARMA(p, q), integration and ARIMA(p, d, q), the Box–Jenkins cycle (identify, estimate, check, forecast), fitting with `statsmodels`, AIC comparison, residual diagnostics, overfitting, overdifferencing.
- **Story and data:** **first application (finance):** the 10-year Treasury yield or a dollar exchange rate (Treasury / Fed H.15 or H.10): the Box–Jenkins cycle on a market series, ending in a forecast band a bond or treasury desk would use. Second application: weekly US gasoline prices (economics, already written). The overdifferencing example in the theory uses monthly inflation; no CO₂. Opening photo: the US Treasury Building. Box and Jenkins' airline passengers as a history box.

### 5.4 Seasonal Decomposition (`seasonal_decomposition.ipynb`)
- **Prerequisites:** 5.1.
- **Owns:** seasonality and its period, additive vs multiplicative models, classical decomposition with moving averages, STL, seasonal adjustment (and what official agencies do, X-13 as a pointer), multiple seasonalities, structural breaks.
- **Story and data:** opening: Christmas shoppers photo and the Census Monthly Retail Trade Survey. Theory thread: US retail sales, raw vs Census-adjusted (classical, STL, robustness in 2020, adjustment), plus the BLS unemployment known-answer check; bike counts only for "two seasonalities at once". **First application (economics):** official seasonal adjustment: US retail sales (Census) and/or the unemployment rate (BLS) seasonally adjusted vs not: what did the month really do? A short finance check: is there a calendar effect in stock returns (January, "sell in May")? Honest answer from the French data. The bike planner is the second application; the stock calendar check comes last. No CO₂.

### 5.5 Forecasting Techniques (`forecasting.ipynb`)
- **Prerequisites:** 5.3, 5.4.
- **Owns:** baselines (naive, seasonal naive, mean), exponential smoothing (simple, Holt, Holt–Winters), seasonal ARIMA, prediction intervals and their coverage, train/test splits in time, rolling-origin backtesting, error metrics (MAE, RMSE, MAPE, MASE), choosing a model by backtest, why simple methods are hard to beat.
- **Story and data:** opening photo: the Philadelphia Fed. Theory thread: US retail sales, not seasonally adjusted (baselines, SES, Holt-Winters, SARIMA, coverage, backtest), pointing back to 5.4 for the data. **First application (economics):** forecasting US inflation, with a rolling-origin backtest against the naive forecast and against professional forecasters (the Philadelphia Fed Survey of Professional Forecasters, if its terms allow): how much better than "inflation stays where it is" can we do? Second and last application: the ERCOT peak and reserve decision (engineering, short). No grocery. The M competitions as a history box.

### 5.6 Introduction to Quantitative Finance (`intro_quantitative_finance.ipynb`)
- **Prerequisites:** 5.1, 5.2 (and 1.4 distributions, 1.5 limit theorems).
- **Owns:** prices and returns (simple, log, compounding, annualizing), the random-walk hypothesis and market efficiency (tested with the tools of 5.1–5.2), the stylized facts of returns (fat tails, no autocorrelation in returns but strong autocorrelation in absolute returns, volatility clustering), rolling volatility, risk and return (excess return, Sharpe ratio), drawdowns, a first look at value at risk (historical), and what Applications to Finance builds next (GARCH, portfolios, options).
- **Story and data:** main thread: a century of US stock market returns from the Kenneth French Data Library (daily and monthly, market and risk-free): what has an investor earned, how bad did it get (1929, 1987, 2008, 2020), and is any of it predictable? Application ending in a number: the historical one-day 99% VaR of a fund that tracks the market, and how much it changes in calm vs stormy years. A history box on Bachelier (1900) and the random walk.

## 6. Stochastic Processes (`src/06.Stochastic_Processes/`)
Topics: Markov Chains · Poisson Processes · Brownian Motion · Stochastic Differential Equations · Applications of Stochastic Models.
- Owns Markov chains (used by Bayesian MCMC and Reinforcement Learning) and geometric Brownian motion (used by option pricing in Finance).

# Part II. Computing with mathematics

The numerical tools, then the equations they solve, then building models with them. Fourier series come before PDEs, which use them.

## 7. General Numerical Methods (`src/07.Numerical_Methods/`)
Topics: Root-Finding Techniques · Numerical Integration · Numerical Differentiation · Error Analysis (floating point, conditioning) · Adaptive Algorithms.
- Owns Newton-Raphson (Gradient Descent cross-references it), finite differences (used for gradient checks in AI tips throughout the book) and floating-point error.

## 8. Numerical Linear Algebra (`src/08.Numerical_Linear_Algebra/`)
Topics: Matrix Decompositions (LU, QR, Cholesky, SVD) · Iterative Solvers · Eigenvalue Problems · Sparse Matrix Techniques · Stability in Computations.
- Owns the SVD as an algorithm. Dimensionality Reduction owns its use for low-rank approximation.

## 9. Ordinary Differential Equations (`src/09.ODEs/`)
Topics: Initial Value Problems · Boundary Value Problems · Numerical Methods for ODEs · Stability Analysis · Systems of ODEs.

## 10. Fourier Analysis (`src/10.Fourier_Analysis/`)
Topics: Fourier Series · Fourier Transform · Discrete Fourier Transform · Fast Fourier Transform · Applications in Signal Processing.

## 11. Partial Differential Equations (`src/11.PDEs/`)
Topics: Classification of PDEs · Analytical Solutions · Finite Difference Methods · Finite Element Methods · Applications of PDEs.
- Owns FEM. Applications to Physics uses it for structural analysis.

## 12. Mathematical Modeling (`src/12.Mathematical_Modeling/`)
Topics: Dimensional Analysis and Scaling · Building Models from Conservation Laws · Heat and Diffusion · Oscillations and Waves · Fitting and Validating a Model.
- Owns how a model is built (assumptions, units, conservation laws), solved with the tools of the sections before it, and checked against data. ODEs and PDEs own the solution methods. Population and disease models belong to Applications to Biology.

## 13. Scientific Computing (`src/13.Scientific_Computing/`)
Topics: Numerical Simulations · High-Performance Computing · Parallel Algorithms · Visualization Techniques · Applications in Science.

# Part III. Learning from data

Regression before Classification, Deep Learning before NLP and Generative AI. Optimization and Information Theory come later, in Part IV: chapters here recall gradient descent, entropy, cross-entropy and KL divergence in a learning bubble and point ahead.

## 14. Regression Models in Machine Learning (`src/14.Regression_ML/`)
Topics: Multiple Linear Regression · Polynomial Regression and Basis Functions · Ridge and Lasso Regression · Nonlinear Regression and Curve Fitting · Model Evaluation Techniques.
- Simple linear regression and its inference are owned by 2.5.

## 15. Classification Models in Machine Learning (`src/15.Classification_ML/`)
Topics: Logistic Regression · Decision Trees · Support Vector Machines · Neural Networks for Classification · Ensemble Methods · Performance Metrics.
- Owns logistic regression as a model (Gradient Descent uses it as an optimization example).

## 16. Clustering Theory (`src/16.Clustering/`)
Topics: K-Means Clustering · Hierarchical Clustering · Density-Based Clustering · Model-Based Clustering (Gaussian mixtures, EM) · Cluster Validation.

## 17. Dimensionality Reduction Techniques (`src/17.Dimensionality_Reduction/`)
Topics: Principal Component Analysis · Low-Rank Approximation with the SVD · t-SNE and UMAP · Feature Selection Methods · Applications in High-Dimensional Data.

## 18. Deep Learning (`src/18.Deep_Learning/`)
Topics: Neural Network Architectures (and backpropagation) · Convolutional Neural Networks · Recurrent Neural Networks · Optimization in Deep Learning · Regularization and Generalization.
- GANs are owned by Generative AI. Transformers are owned by NLP.
- Comes before Optimization: recalls gradient descent in a learning bubble and points ahead to the Gradient Descent chapter.

## 19. Natural Language Processing (`src/19.NLP/`)
Topics: Text Preprocessing · Word Embeddings · Sequence Models · Transformer Architectures · Applications in NLP.
- Owns attention and transformers.

## 20. Generative Artificial Intelligence (`src/20.Generative_AI/`)
Topics: Variational Autoencoders · Generative Adversarial Networks · Diffusion Models · Text-to-Image Models · Ethical Considerations.

# Part IV. Decisions and networks

Optimization first, because Operations Research and Game Theory both use linear programming. Reinforcement Learning last: it uses Markov chains (Part I), Deep Learning (Part III) and the ideas of this part.

## 21. Optimization (`src/21.Optimization/`)
Topics: Linear Programming (complete the existing skeleton) · Nonlinear Programming · Convex Optimization · Integer Programming · Gradient Descent (complete the existing notebook: fix typos and write "Other variations, more algorithms").
- Gradient Descent owns SGD, mini-batch, momentum, and adaptive methods (AdaGrad, RMSProp, Adam). Deep Learning's optimization topic covers training practice and cross-references these.
- Owns integer programming. Operations Research owns modeling real problems and cross-references these methods.

## 22. Graph Theory and Network Analysis (`src/22.Graph_Theory/`)
Topics: Graph Representations · Graph Algorithms · Centrality Measures · Community Detection · Applications in Network Science.

## 23. Information Theory (`src/23.Information_Theory/`)
Topics: Entropy and Mutual Information · Shannon's Theorems · Data Compression · Information Channels · Applications in Machine Learning (cross-entropy, KL divergence).

## 24. Operations Research (`src/24.Operations_Research/`)
Topics: Optimization Models (formulating real problems) · Queuing Theory · Simulation Methods · Supply Chain Optimization · Decision Analysis.

## 25. Game Theory (`src/25.Game_Theory/`)
Topics: Nash Equilibria · Zero-Sum Games · Cooperative Games · Evolutionary Game Theory · Applications in Economics.

## 26. Reinforcement Learning (`src/26.Reinforcement_Learning/`)
Topics: Markov Decision Processes · Q-Learning · Policy Gradient Methods · Deep Reinforcement Learning · Applications in Game AI.

# Part V. Applications

Each section uses tools from all the previous parts.

## 27. Applications to Biology and Epidemiology (`src/27.Applications_Biology/`)
Topics: Population Dynamics · Disease Modeling · Bioinformatics Algorithms · Statistical Genetics · Computational Neuroscience.

## 28. Applications to Material Science and Physics (`src/28.Applications_Physics/`)
Topics: Molecular Dynamics Simulations · Computational Quantum Mechanics · Finite Element Analysis of Structures · Phase Field Modeling · Applications in Condensed Matter Physics.

## 29. Applications to Finance (`src/29.Applications_Finance/`)
Topics: Portfolio Optimization · Risk Management · Option Pricing Models · Algorithmic Trading · Financial Time Series Analysis (volatility, GARCH).
