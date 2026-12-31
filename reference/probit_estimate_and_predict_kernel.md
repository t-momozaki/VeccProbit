# Grid search and prediction in one pass

All grid rows use the same quasi-Monte Carlo points, ordering and
conditioning sets, chosen at the first row. The prediction uses new
points.

## Usage

``` r
probit_estimate_and_predict_kernel(
  locs,
  y,
  x_new,
  cov_name,
  cov_params_grid,
  mean,
  mean_new,
  m_nn,
  tilt,
  n_samples,
  reorder,
  n_threads
)
```

## Arguments

- locs, y, cov_name, mean, mean_new:

  As in
  [`probit_predict_kernel()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict_kernel.md).

- x_new:

  Test locations, \\n\_{test} \times d\\.

- cov_params_grid:

  One candidate per row, each `c(sigma2, alpha...)`.

- m_nn, tilt, n_samples, reorder, n_threads:

  As in
  [`probit_predict()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict.md).

## Value

A list with `prob`, `rel_err`, `log_numer`, `log_denom`, `log_lik` (one
per grid row), `best_index` (1-based; 0 if no row could be evaluated),
`ok` and `n_tilt_failed`, the number of grid rows at which VSOV was used
because the solver for the tilting parameter did not converge.
