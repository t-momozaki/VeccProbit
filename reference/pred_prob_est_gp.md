# Estimate hyperparameters and predict in one call

Runs the grid search of
[`estimate_gp_params()`](https://t-momozaki.github.io/VeccProbit/reference/estimate_gp_params.md)
and then predicts at the selected hyperparameters.

## Usage

``` r
pred_prob_est_gp(
  y,
  locs,
  x_new,
  cov_name,
  cov_params_grid,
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

- mean_new:

  Prior mean at the test locations: a single number or a vector of
  length `nrow(x_new)`. Defaults to 0. If either mean is not 0, give
  both.

## Value

A list with `prob` and `rel_err` (one per test location, `NA` as in
[`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md)
where the probability could not be computed), `best` (the selected
parameter row), `best_index`, `best_log_lik`, and `log_lik` (the value
at every grid row, `-Inf` where it could not be computed). If all values
of `log_lik` are `-Inf`, the other elements are `NA` and a warning is
given.

## Details

With an anisotropic kernel, or with `reorder = "fic"`, `"vecchia"` or
`"univar"`, the result can depend on which row of the grid comes first,
because the ordering and the conditioning sets are chosen at the first
row and reused for the other rows and the prediction. To choose them for
each row, use
[`estimate_gp_params()`](https://t-momozaki.github.io/VeccProbit/reference/estimate_gp_params.md)
followed by
[`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md).

The results depend on random numbers, and `rel_err` can underestimate
the Monte Carlo error; see the Details of
[`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md).

## See also

[`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md),
[`estimate_gp_params()`](https://t-momozaki.github.io/VeccProbit/reference/estimate_gp_params.md)

## Examples

``` r
set.seed(1)
n <- 150
locs <- matrix(runif(n * 2), n, 2)
K <- build_omega(locs, "matern15", c(1, 0.3))
f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
y <- as.integer(runif(n) < pnorm(f))
x_new <- matrix(runif(6), 3, 2)

grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2), range = c(0.2, 0.4)))
res <- pred_prob_est_gp(y, locs, x_new, "matern15", grid, m = 20,
                        n_samples = 3000)
res$best
#> sigma2  range 
#>    0.5    0.2 
res$prob
#> [1] 0.3078700 0.3414746 0.2743103
```
