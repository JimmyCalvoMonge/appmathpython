# Notation

Shared across the whole book so that a reader moving between sections never has to re-learn symbols. When a topic needs a symbol that is not here, add it here.

## General

| Object | Notation | Notes |
|---|---|---|
| Scalars | $x, a, \alpha$ | lowercase italic |
| Vectors | $x \in \mathbb{R}^n$, entries $x_j$ | lowercase; column vectors; bold is not used (as in Gradient Descent) |
| Matrices | $A, X$ | uppercase; entries $a_{ij}$; transpose $A^t$ |
| Data matrix | $X \in \mathbb{R}^{n \times p}$ | $n$ observations (rows), $p$ variables (columns); row $i$ is $x^i$ |
| Response | $y = (y_1, \dots, y_n)$ | |
| Parameters | $\theta$; intercept $\theta_0$ | as in Gradient Descent |
| Predictions | $\hat{y}$ | hats mark estimates in general: $\hat{\theta}$, $\hat{\mu}$ |
| Norm | $\lVert x \rVert$ | Euclidean unless stated |
| Gradient, Hessian | $\nabla f$, $\nabla^2 f$ | |
| Iterates | $x_0, x_1, \dots, x_k$ | index $k$ for iterations |
| Learning rate, tolerance | $\alpha$, $\tau$ | |
| Sets of numbers | $\mathbb{R}, \mathbb{N}, \mathbb{Z}, \mathbb{C}$ | |
| Open interval | $]a, b[$ | as in Gradient Descent; closed $[a, b]$ |

## Probability and statistics

| Object | Notation |
|---|---|
| Probability | $P(A)$, conditional $P(A \mid B)$ |
| Random variables | uppercase $X, Y$; observed values lowercase $x, y$ |
| Expectation, variance, covariance | $\mathbb{E}[X]$, $\operatorname{Var}(X)$, $\operatorname{Cov}(X,Y)$ |
| Population parameters | $\mu$, $\sigma^2$, $\rho$ |
| Sample statistics | $\bar{x}$, $s^2$ (with $n-1$), $r$ |
| Distribution of | $X \sim N(\mu, \sigma^2)$, $\operatorname{Bin}(n,p)$, $\operatorname{Poisson}(\lambda)$, $\operatorname{Exp}(\lambda)$, $U(a,b)$ |
| Density, CDF | $f_X(x)$, $F_X(x)$ |
| Standard normal | $Z$, density $\varphi$, CDF $\Phi$, quantile $z_{\alpha}$ |
| i.i.d. sample | $X_1, \dots, X_n$ |
| Hypotheses | $H_0$, $H_1$; significance level $\alpha$; p-value $p$ |

| Sums of squares and cross-products | $S_{xx} = \sum (x_i-\bar{x})^2$, $S_{xy} = \sum (x_i-\bar{x})(y_i-\bar{y})$ |
| Model errors, residuals | $\varepsilon_i$ (unobserved), $e_i = y_i - \hat{y}_i$ |
| Regression sums of squares | $\mathrm{SST} = \mathrm{SSR} + \mathrm{SSE}$ (total, regression, error) |
| Hat value (leverage) | $h_{ii}$ |
| Rank, Spearman correlation | $R(x_i)$, $r_s$ |

When the data matrix $X$ and a random variable $X$ could be confused in the same notebook, say which is meant in the text.

## Differential equations and numerics

| Object | Notation |
|---|---|
| Derivatives | $y'(t)$, $\dfrac{dy}{dt}$; partial $\dfrac{\partial u}{\partial x}$ or $u_x$ |
| Time step, grid spacing | $h$, $\Delta t$, $\Delta x$ |
| Approximation at step $k$ | $y_k \approx y(t_k)$ |
| Error | $e_k = y(t_k) - y_k$; order $O(h^p)$ |
