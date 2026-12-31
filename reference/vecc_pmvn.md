# Vecchia approximation of a multivariate normal probability

Estimates \\\log P(a \< X \< b)\\ for \\X \sim N(0, \Sigma)\\ using the
Vecchia approximation of Cao and Katzfuss (2025).

## Usage

``` r
vecc_pmvn(a, b, Sigma_r, m_nn, tilt, n_samples, reorder)
```

## Arguments

- a, b:

  Integration limits; may contain `-Inf` and `Inf`.

- Sigma_r:

  Covariance matrix.

- m_nn:

  Conditioning set size. The approximation is exact once
  `m_nn >= nrow(Sigma_r) - 1`.

- tilt:

  Use minimax exponential tilting (VMET). `FALSE` gives the untilted
  separation-of-variables estimator (VSOV).

- n_samples:

  Number of quasi-Monte-Carlo points.

- reorder:

  Variable ordering: 0 none, 1 fully independent conditional, 2 Vecchia,
  3 univariate.

## Value

A list with `log_prob`, `rel_err` and `ok`.
