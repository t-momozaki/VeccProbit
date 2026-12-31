# Probit-GP predictive probabilities

Computes \\P(y\_{new} = 1 \mid y)\\ at one or more test locations using
the ratio estimator of Cao, Durante and Genton (2022) under the Vecchia
approximation. The numerator and the denominator use the same Monte
Carlo samples, which reduces the Monte Carlo error of the ratio.

## Usage

``` r
probit_predict(
  y,
  Omega_r,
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

- y:

  Binary responses (0/1), length n.

- Omega_r:

  GP covariance of the training locations (\\n \times n\\, including the
  marginal variance).

- Omega_cross:

  Cross-covariance, \\n \times n\_{test}\\, with
  `Omega_cross[i, t] = K(x_i, x_new_t)`.

- omega_new:

  Prior variances `K(x_new_t, x_new_t)`, length n_test.

- mean:

  GP prior mean at the training locations, length n. Enters only through
  the integration limits \\b = D \xi\\.

- mean_new:

  GP prior mean at the test locations, length n_test.

- m_nn:

  Vecchia conditioning-set size.

- tilt:

  Use minimax exponential tilting (VMET) rather than plain separation of
  variables (VSOV).

- n_samples:

  Number of quasi-Monte-Carlo points.

- reorder:

  Variable ordering: 0 none, 1 fully independent conditional, 2 Vecchia,
  3 univariate.

- n_threads:

  Number of OpenMP threads for the Monte Carlo sampling. The result does
  not depend on the number of threads.

## Value

A list with `prob`, `log_numer`, `log_denom`, `rel_err`, `ok` and
`tilt_failed`. `prob` is `NA` where it could not be computed.
`tilt_failed` is `TRUE` if tilting was requested but its solver did not
converge, so that VSOV was used.
