# Log marginal likelihood of a probit Gaussian process model

Computes the log marginal likelihood \\\log p(y) = \log \Phi_n(D \xi;\\
I + D \Omega D)\\, where \\\Phi_n(\cdot;\\ \Sigma)\\ is the cumulative
distribution function of the \\n\\-variate normal distribution with mean
zero and covariance matrix \\\Sigma\\, \\D = \mathrm{diag}(2 y_i - 1)\\,
and \\\xi\\ and \\\Omega\\ are the prior mean and covariance matrix at
the training locations.

## Usage

``` r
log_marginal_likelihood(
  y,
  locs,
  cov_name,
  cov_params,
  m = 100L,
  method = c("VMET", "VSOV"),
  reorder = c("random", "none", "sumcoord", "fic", "vecchia", "univar"),
  n_samples = 30000L,
  n_threads = 1L,
  mean = 0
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

## Value

The estimated log marginal likelihood (a single number), or `-Inf` if it
could not be computed.

## Details

The value depends on random numbers. To compare the values for different
parameters or covariance kernels, call
[`set.seed()`](https://rdrr.io/r/base/Random.html) with the same value
before each call.

If the prior mean is \\z^\top \beta\\ for covariates \\z\\ and \\\beta\\
is unknown, \\\beta\\ can be estimated by maximizing this function, with
the same seed for every value of \\\beta\\.

## See also

[`estimate_gp_params()`](https://t-momozaki.github.io/VeccProbit/reference/estimate_gp_params.md),
[`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md)

## Examples

``` r
set.seed(1)
n <- 100
locs <- matrix(runif(n * 2), n, 2)
K <- build_omega(locs, "matern15", c(1, 0.3))
f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
y <- as.integer(runif(n) < pnorm(f))

log_marginal_likelihood(y, locs, "matern15", c(1, 0.3), m = 20,
                        n_samples = 5000)
#> [1] -67.44637
```
