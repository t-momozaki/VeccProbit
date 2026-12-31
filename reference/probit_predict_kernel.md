# Probit-GP predictive probabilities from a named kernel

As
[`probit_predict()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict.md),
but the training covariance is evaluated from the locations and the
kernel on demand.

## Usage

``` r
probit_predict_kernel(
  locs,
  y,
  cov_name,
  alpha,
  sigma2,
  Omega_cross,
  omega_new,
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

- locs:

  Training locations, \\n \times d\\.

- y:

  Binary responses (0/1), length n.

- cov_name:

  Kernel name (see
  [`build_omega()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)).

- alpha:

  Correlation parameters (the kernel parameters after the marginal
  variance).

- sigma2:

  GP marginal variance.

- Omega_cross, omega_new:

  Cross-covariances to the test points and their prior variances, as in
  [`probit_predict()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict.md).

- mean, mean_new, m_nn, tilt, n_samples, reorder, n_threads:

  As in
  [`probit_predict()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict.md).

## Value

As
[`probit_predict()`](https://t-momozaki.github.io/VeccProbit/reference/probit_predict.md).
