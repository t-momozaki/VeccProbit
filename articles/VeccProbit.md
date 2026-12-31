# Predictive probabilities for probit Gaussian process models

This vignette shows how to compute predictive probabilities for binary
responses under a probit Gaussian process model with VeccProbit.
VeccProbit is designed for large datasets: its time and memory grow
linearly with the number of observations $`n`$ after a one-time setup,
whereas computing with a dense Cholesky factor takes $`O(n^3)`$ time.

We first compute the probabilities with fixed hyperparameters. We then
describe how to estimate the hyperparameters, how to choose the
conditioning-set size, and how to use a nonzero prior mean. This
vignette assumes that the reader is familiar with probit Gaussian
process models. See the help pages, such as
[`?pred_prob`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md),
for details on the arguments.

## Computing predictive probabilities

For binary responses $`y_i \in \{0, 1\}`$ observed at locations
$`\mathbf{x}_i`$, the probit Gaussian process model is
``` math
  y_i \sim \mathrm{Bernoulli}\!\bigl(\Phi(f(\mathbf{x}_i))\bigr), \qquad
  f \sim \mathrm{GP}(0, K),
```
where $`\Phi`$ is the standard normal CDF and $`K`$ is a covariance
kernel with marginal variance $`\sigma^2`$. VeccProbit computes the
predictive probability $`P(y_{n+1} = 1 \mid \mathbf{y})`$ at test
locations.

Cao, Durante and Genton (2022) show that this probability is a ratio of
two multivariate normal probabilities, of dimensions $`n + 1`$ and
$`n`$. VeccProbit evaluates both with the Vecchia approximation of Cao
and Katzfuss (2025).

The examples use binary responses simulated from the model at 400
locations in the unit square.

``` r

library(VeccProbit)
set.seed(1)

n <- 400
locs <- matrix(runif(n * 2), n, 2)
K <- build_omega(locs, "matern15", c(1, 0.2))          # c(sigma2, range)
f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
y <- as.integer(runif(n) < pnorm(f))
```

[`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md)
takes the responses, their locations, the test locations, and the name
and parameters of the covariance kernel. The first parameter is always
$`\sigma^2`$;
[`?build_omega`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
lists the covariance kernels and their parameters.

``` r

x_new <- matrix(runif(10), 5, 2)
pred_prob(y, locs, x_new, "matern15", c(1, 0.2))
#>        prob      rel_err
#> 1 0.9154660 0.0002366808
#> 2 0.6217287 0.0007695413
#> 3 0.9184702 0.0002346440
#> 4 0.8937024 0.0003008167
#> 5 0.9480917 0.0001840391
```

`prob` is the predictive probability and `rel_err` its relative Monte
Carlo standard error; see
[`?pred_prob`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md)
for details.

## Estimating the hyperparameters

In practice, the hyperparameters are unknown and are estimated from the
data.
[`estimate_gp_params()`](https://t-momozaki.github.io/VeccProbit/reference/estimate_gp_params.md)
selects them by a grid search on the marginal likelihood. Each row of
`grid` is one candidate. Choose the candidate values of `range` so that
the effective range, the distance at which the correlation drops to
0.05, covers about 20% to 80% of the largest distance between the
locations. For `"matern15"`, the effective range is about 4.7 times
`range`, and the largest distance here is about 1.3, so the candidate
values should cover about 0.06 to 0.22. If the selected value of a
parameter is its smallest or largest candidate, add candidates beyond
it.

``` r

grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2),
                              range  = c(0.05, 0.1, 0.2, 0.4)))
est <- estimate_gp_params(y, locs, "matern15", grid, m = 30, n_samples = 5000)
est$best
#> sigma2  range 
#>    1.0    0.2
pred_prob(y, locs, x_new, "matern15", est$best)
#>        prob      rel_err
#> 1 0.9160589 2.934150e-04
#> 2 0.6223604 5.266848e-04
#> 3 0.9190688 2.781858e-04
#> 4 0.8933022 2.004835e-04
#> 5 0.9481626 9.110583e-05
```

[`pred_prob_est_gp()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob_est_gp.md)
does the search and the prediction in one call, with the same `m` and
`n_samples` for both.

``` r

res <- pred_prob_est_gp(y, locs, x_new, "matern15", grid, m = 30,
                        n_samples = 5000)
res$best
#> sigma2  range 
#>    1.0    0.2
res$prob
#> [1] 0.9189101 0.6551189 0.9213749 0.9064535 0.9432338
```

## Choosing the conditioning-set size

The prediction uses the Vecchia approximation, which conditions each
variable on at most `m` others. A larger `m` generally reduces the
approximation error and increases the computation time. `rel_err`
measures the Monte Carlo error, not the approximation error. To check
the approximation error, increase `m` until the probabilities stabilize.
The ordering of the training locations and the quasi-Monte Carlo points
are random. Use the same seed for each call to compare only the effect
of `m`:

``` r

m_values <- c(10, 30, 100, 200)
prob <- sapply(m_values, function(m) {
  set.seed(2)
  pred_prob(y, locs, x_new, "matern15", c(1, 0.2), m = m)$prob
})
colnames(prob) <- paste0("m=", m_values)
round(prob, 3)
#>       m=10  m=30 m=100 m=200
#> [1,] 0.916 0.919 0.917 0.916
#> [2,] 0.719 0.658 0.622 0.619
#> [3,] 0.915 0.922 0.920 0.919
#> [4,] 0.889 0.905 0.894 0.894
#> [5,] 0.931 0.944 0.949 0.950
```

Here the probabilities for `m = 100`, the default, and `m = 200` are
nearly identical.

With `n_threads`, the Monte Carlo sampling runs in parallel where R
supports OpenMP:

``` r

pred_prob(y, locs, x_new, "matern15", c(1, 0.2), n_threads = 4)
```

## Using a nonzero prior mean

The prior mean of $`f`$ is 0 by default. To use a nonzero prior mean,
such as $`\mathbf{z}^\top\boldsymbol\beta`$ for covariates
$`\mathbf{z}`$ and known coefficients $`\boldsymbol\beta`$, specify its
values at the training locations in `mean` and at the test locations in
`mean_new`. Here $`\mathbf{z} = (1, x_1)^\top`$, where $`x_1`$ is the
first coordinate, and $`\boldsymbol\beta = (-1, 2)^\top`$:

``` r

beta  <- c(-1, 2)
Z     <- cbind(1, locs[, 1])
Z_new <- cbind(1, x_new[, 1])
y_mu  <- as.integer(runif(n) < pnorm(Z %*% beta + f))
pred_prob(y_mu, locs, x_new, "matern15", c(1, 0.2),
          mean = Z %*% beta, mean_new = Z_new %*% beta)
#>        prob      rel_err
#> 1 0.9589694 0.0002062226
#> 2 0.8132167 0.0004756347
#> 3 0.9610650 0.0002001514
#> 4 0.9297369 0.0002005800
#> 5 0.8887660 0.0003257618
```

## References

Cao, J., Durante, D. and Genton, M. G. (2022). Scalable computation of
predictive probabilities in probit models with Gaussian process priors.
*Journal of Computational and Graphical Statistics*.
[doi:10.1080/10618600.2022.2036614](https://doi.org/10.1080/10618600.2022.2036614)

Cao, J. and Katzfuss, M. (2025). Linear-cost Vecchia approximation of
multivariate normal probabilities. *Journal of the American Statistical
Association*.
[doi:10.1080/01621459.2025.2546586](https://doi.org/10.1080/01621459.2025.2546586)
