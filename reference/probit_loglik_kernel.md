# Probit-GP log marginal likelihood from a named kernel

Evaluates \\\log \Phi_n(D \xi;\\ I + D \Omega D)\\ with the covariance
taken from the kernel on demand.

## Usage

``` r
probit_loglik_kernel(
  locs,
  y,
  cov_name,
  alpha,
  sigma2,
  mean,
  m_nn,
  tilt,
  n_samples,
  reorder,
  n_threads
)
```

## Arguments

- locs, y, cov_name, alpha, sigma2, mean:

  As in
  [`probit_predict_kernel()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict_kernel.md).

- m_nn, tilt, n_samples, reorder, n_threads:

  As in
  [`probit_predict()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict.md).

## Value

A list with `log_lik`, which is `-Inf` if it could not be computed, and
`tilt_failed`, as in
[`probit_predict()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict.md).
