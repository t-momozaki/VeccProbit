# Estimate Gaussian process hyperparameters by grid search

Computes the log marginal likelihood at each row of a grid of
hyperparameters and returns the row with the largest value.

## Usage

``` r
estimate_gp_params(
  y,
  locs,
  cov_name,
  cov_params_grid,
  m = 100L,
  method = c("VMET", "VSOV"),
  reorder = c("random", "none", "sumcoord", "fic", "vecchia", "univar"),
  n_samples = 30000L,
  n_threads = 1L,
  mean = 0,
  seed = NULL
)
```

## Arguments

- y:

  Binary responses, 0/1 or logical, length n.

- locs:

  Training locations, an \\n \times d\\ matrix or data frame. For \\d =
  1\\, a vector of length n is also accepted.

- cov_name:

  Covariance kernel; see
  [`build_omega()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
  for the choices.

- cov_params_grid:

  A matrix with one candidate parameter vector per row, each of the form
  accepted by `cov_params` in
  [`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md).
  See
  [`vignette("VeccProbit")`](https://t-momozaki.github.io/VeccProbit/articles/VeccProbit.md)
  for how to choose the candidates.

- m:

  Vecchia conditioning-set size (default 100). A larger `m` generally
  reduces the approximation error and increases the computation time.
  Increase `m` until the results stabilize; a larger `m` may be needed
  when the marginal variance `sigma2` is small. The approximation is
  exact when `m = n`. If `m` is larger than `n`, `m = n` is used.

- method:

  `"VMET"` (minimax exponential tilting, the default) or `"VSOV"`
  (separation of variables without tilting). For a comparison, see the
  Details of
  [`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md).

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
    the Details of
    [`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md).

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

- seed:

  Optional integer seed for the random ordering and the quasi-Monte
  Carlo points. To compare `best_log_lik` between covariance kernels,
  use the same `seed`, `m` and `n_samples`.

## Value

A list with `best` (the best parameter row), `best_index`,
`best_log_lik`, and `log_lik` (the value at every grid row, `-Inf` where
it could not be computed). If all values of `log_lik` are `-Inf`, the
other elements are `NA` and a warning is given.

## Details

A different `seed` can select a different row; a larger `m` or
`n_samples` makes this less likely.

## See also

[`log_marginal_likelihood()`](https://t-momozaki.github.io/VeccProbit/reference/log_marginal_likelihood.md),
[`pred_prob_est_gp()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob_est_gp.md)

## Examples

``` r
set.seed(1)
n <- 100
locs <- matrix(runif(n * 2), n, 2)
K <- build_omega(locs, "matern15", c(1, 0.3))
f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
y <- as.integer(runif(n) < pnorm(f))

grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2), range = c(0.2, 0.4)))
est <- estimate_gp_params(y, locs, "matern15", grid, m = 20, n_samples = 3000)
est$best
#> sigma2  range 
#>    0.5    0.4 
```
