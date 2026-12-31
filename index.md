# VeccProbit

VeccProbit computes predictive probabilities for binary responses under
probit Gaussian process models. Each predictive probability is a ratio
of two multivariate normal probabilities ([Cao, Durante and Genton,
2022](https://doi.org/10.1080/10618600.2022.2036614)), and computing it
with a dense Cholesky factor takes $`O(n^3)`$ time for $`n`$
observations. VeccProbit uses the Vecchia approximation of [Cao and
Katzfuss (2025)](https://doi.org/10.1080/01621459.2025.2546586) instead,
and its time and memory grow linearly with $`n`$ after a one-time setup.

## Installation

``` r

# install.packages("remotes")
remotes::install_github("t-momozaki/VeccProbit")
```

## Example

``` r

library(VeccProbit)
set.seed(1)

# Simulate binary responses at 400 locations: a latent GP, then a
# Bernoulli(Phi(f)) draw.
n    <- 400
locs <- matrix(runif(n * 2), n, 2)
K    <- build_omega(locs, "matern15", c(1, 0.2))  # c(sigma2, range)
f    <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
y    <- as.integer(runif(n) < pnorm(f))

# Predict at three test locations.
x_new <- matrix(runif(6), 3, 2)
pred_prob(y, locs, x_new, "matern15", c(1, 0.2))
#>        prob      rel_err
#> 1 0.6600462 0.0004719914
#> 2 0.7594794 0.0005702794
#> 3 0.9191291 0.0003506939
```

`prob` is the predictive probability and `rel_err` its relative Monte
Carlo standard error.

## Functions

- [`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md)
  computes predictive probabilities for fixed hyperparameters.
- [`estimate_gp_params()`](https://t-momozaki.github.io/VeccProbit/reference/estimate_gp_params.md)
  selects the hyperparameters by a grid search on the marginal
  likelihood, which
  [`log_marginal_likelihood()`](https://t-momozaki.github.io/VeccProbit/reference/log_marginal_likelihood.md)
  evaluates.
- [`pred_prob_est_gp()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob_est_gp.md)
  does the grid search and the prediction in one call.
- [`build_omega()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
  and
  [`build_omega_cross()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
  build the covariance matrices; their help page lists the available
  covariance kernels.

The [introductory
vignette](https://t-momozaki.github.io/VeccProbit/articles/VeccProbit.html)
shows how to use them together and how to choose the conditioning-set
size.

## References

Cao, J., Durante, D. and Genton, M. G. (2022). Scalable computation of
predictive probabilities in probit models with Gaussian process priors.
*Journal of Computational and Graphical Statistics*.
[doi:10.1080/10618600.2022.2036614](https://doi.org/10.1080/10618600.2022.2036614)

Cao, J. and Katzfuss, M. (2025). Linear-cost Vecchia approximation of
multivariate normal probabilities. *Journal of the American Statistical
Association*.
[doi:10.1080/01621459.2025.2546586](https://doi.org/10.1080/01621459.2025.2546586)

## License

MIT. See `inst/COPYRIGHTS` for third-party notices covering the bundled
C++.
