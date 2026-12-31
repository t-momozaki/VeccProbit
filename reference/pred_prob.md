# Predictive probabilities for a probit Gaussian process model

Computes \\P(y\_{new} = 1 \mid y)\\ at one or more test locations for
the model \\y_i \sim \mathrm{Bernoulli}(\Phi(f(x_i)))\\ with a Gaussian
process prior on \\f\\. The predictive probability is the ratio of two
multivariate normal probabilities (Cao, Durante and Genton, 2022),
evaluated with the Vecchia approximation of Cao and Katzfuss (2025).

## Usage

``` r
pred_prob(
  y,
  locs,
  x_new,
  cov_name,
  cov_params,
  m = 100L,
  method = c("VMET", "VSOV"),
  reorder = c("random", "none", "sumcoord", "fic", "vecchia", "univar"),
  n_samples = 30000L,
  n_threads = 1L,
  mean = 0,
  mean_new = 0
)
```

## Arguments

- y:

  Binary responses, 0/1 or logical, length n.

- locs:

  Training locations, an \\n \times d\\ matrix or data frame. For \\d =
  1\\, a vector of length n is also accepted.

- x_new:

  Test locations: a \\d\\-vector for a single point, or an \\n\_{test}
  \times d\\ matrix or data frame.

- cov_name:

  Covariance kernel; see
  [`build_omega()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
  for the choices.

- cov_params:

  Covariance parameters, such as `c(sigma2, range)`, where `sigma2` is
  the marginal variance; see
  [`build_omega()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md).

- m:

  Vecchia conditioning-set size (default 100). A larger `m` generally
  reduces the approximation error and increases the computation time.
  Increase `m` until the results stabilize; a larger `m` may be needed
  when the marginal variance `sigma2` is small. The approximation is
  exact when `m = n`. If `m` is larger than `n`, `m = n` is used.

- method:

  `"VMET"` (minimax exponential tilting, the default) or `"VSOV"`
  (separation of variables without tilting). For a comparison, see the
  Details of `pred_prob()`.

- reorder:

  Ordering of the training locations. Each location is conditioned on at
  most `m` of the locations placed before it, so the approximation
  depends on the ordering.

  - `"random"` (the default): a random ordering.

  - `"none"`: the order of the rows of `locs`.

  - `"sumcoord"`: increasing sum of the coordinates.

  - `"fic"`, `"vecchia"`, `"univar"`: the reorderings described in Cao
    and Katzfuss (2025), based on the fully independent conditional
    approximation, the Vecchia approximation, and the exact covariance.
    They require more computation time when `n` or `m` is large, and
    `"univar"` also requires \\O(n^2)\\ memory. For a comparison, see
    the Details of `pred_prob()`.

- n_samples:

  Number of quasi-Monte Carlo points (default 30000). A larger value
  reduces the Monte Carlo error and increases the computation time.

- n_threads:

  Number of threads for the Monte Carlo sampling (default 1). The result
  does not depend on it. More than 12 threads give no further speedup,
  and the memory grows with the number of threads. Has no effect where R
  does not support OpenMP.

- mean:

  Prior mean of the Gaussian process at the training locations: a single
  number, or a vector of length n. Defaults to 0.

- mean_new:

  Prior mean at the test locations: a single number or a vector of
  length `nrow(x_new)`. Defaults to 0. If either mean is not 0, give
  both.

## Value

A data frame with one row per test location and columns `prob` (the
predictive probability) and `rel_err` (its relative Monte Carlo standard
error; see Details). If the probability cannot be computed at a test
location, both are `NA` and a warning is given. `rel_err` is also `NA`
when it cannot be computed, as when `prob` is 0.

## Details

For fixed `m` and `n_samples`, the time and the memory of each call are
linear in \\n\\, except for the search for the conditioning sets. To
predict at several test locations, give them in one call, which takes
less time than separate calls.

`rel_err` measures the Monte Carlo error, not the approximation error,
and it can underestimate the Monte Carlo error when `n` or `sigma2` is
large. The results depend on random numbers; use
[`set.seed()`](https://rdrr.io/r/base/Random.html) to reproduce them. To
check the results, repeat the call with different seeds. If the
estimates differ, increase `n_samples` or `m`.

In our experiments, `"VMET"` had a smaller Monte Carlo error than
`"VSOV"`, and the reorderings `"fic"`, `"vecchia"` and `"univar"` did
not consistently give smaller errors than the other orderings.

## References

Cao, J., Durante, D. and Genton, M. G. (2022). Scalable computation of
predictive probabilities in probit models with Gaussian process priors.
*Journal of Computational and Graphical Statistics*.

Cao, J. and Katzfuss, M. (2025). Linear-cost Vecchia approximation of
multivariate normal probabilities. *Journal of the American Statistical
Association*.

## See also

[`pred_prob_est_gp()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob_est_gp.md)
to estimate the hyperparameters and predict in one call,
[`build_omega()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
for the covariance kernels, and
[`vignette("VeccProbit")`](https://t-momozaki.github.io/VeccProbit/articles/VeccProbit.md)
for an introduction.

## Examples

``` r
set.seed(1)
n <- 200
locs <- matrix(runif(n * 2), n, 2)
K <- build_omega(locs, "matern15", c(1, 0.3))
f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
y <- as.integer(runif(n) < pnorm(f))

# One test location
pred_prob(y, locs, c(0.5, 0.5), "matern15", c(1, 0.3), m = 30)
#>        prob      rel_err
#> 1 0.8655008 0.0001302435

# Several test locations, one per row
x_new <- matrix(runif(6), 3, 2)
pred_prob(y, locs, x_new, "matern15", c(1, 0.3), m = 30)
#>        prob      rel_err
#> 1 0.7861347 0.0002533550
#> 2 0.7439256 0.0002242309
#> 3 0.7484064 0.0001772385
```
