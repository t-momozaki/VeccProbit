# Gaussian process covariance and cross-covariance

Build the GP covariance matrix, or the cross-covariance between training
and test locations, for a chosen kernel. These functions are only needed
to simulate data or to inspect a covariance matrix; the other functions
compute the covariances from the locations.

## Usage

``` r
build_omega(locs, cov_name, cov_params)

build_omega_cross(locs, x_new, cov_name, cov_params)
```

## Arguments

- locs:

  Training locations, an \\n \times d\\ matrix or data frame. For \\d =
  1\\, a vector of length n is also accepted.

- cov_name:

  Kernel name (see Details).

- cov_params:

  Numeric vector `c(sigma2, ...)` (see Details).

- x_new:

  Test locations: a \\d\\-vector for a single point, or an \\n\_{test}
  \times d\\ matrix or data frame.

## Value

`build_omega()` returns the \\n \times n\\ covariance matrix;
`build_omega_cross()` returns the \\n \times n\_{test}\\
cross-covariance.

## Details

The covariance is the marginal variance `sigma2` times a correlation.
`cov_params` always begins with `sigma2`, followed by the correlation
parameters of the kernel. In the table, \\r\\ is the Euclidean distance
between two locations divided by `range`:

|  |  |  |
|----|----|----|
| **`cov_name`** | **`cov_params`** | **Correlation** |
| `"matern05"`, `"exponential"` | `c(sigma2, range)` | \\\exp(-r)\\ |
| `"matern15"` | `c(sigma2, range)` | \\(1 + r)\exp(-r)\\ |
| `"matern25"` | `c(sigma2, range)` | \\(1 + r + r^2/3)\exp(-r)\\ |
| `"sqexp"` | `c(sigma2, range)` | \\\exp(-r^2/2)\\ |
| `"sqexp_aniso"` | `c(sigma2, a_1, ..., a_d)` | \\\exp\\-\sum_k a_k^2 (x_k - x'\_k)^2\\\\ |
| `"matern_isotropic"` | `c(sigma2, range, smoothness)` | \\2^{1-\nu} \Gamma(\nu)^{-1} r^\nu K\_\nu(r)\\ |
| `"matern_anisotropic"` | `c(sigma2, range_1, ..., range_d, smoothness)` | the same, with \\r\\ as below |

For `"matern_anisotropic"`, \\r^2 = \sum_k (x_k - x'\_k)^2 /
range_k^2\\. Here \\\nu\\ is the smoothness, at most 100, and \\K\_\nu\\
is the modified Bessel function of the second kind. In `"sqexp_aniso"`,
`a_k` multiplies coordinate \\k\\, so a larger `a_k` gives a faster
decay.

The Matern kernels do not include the factor \\\sqrt{2\nu}\\ that is
common in other parameterizations: `range` here is the length scale of
those parameterizations divided by \\\sqrt{2\nu}\\.

The effective range, the distance at which the correlation drops to
0.05, is about 3.0 times `range` for `"matern05"`, 4.7 times for
`"matern15"`, 5.9 times for `"matern25"`, and 2.4 times for `"sqexp"`.

## Examples

``` r
locs  <- matrix(runif(20), 10, 2)
x_new <- matrix(runif(6), 3, 2)

# Marginal variance 1.5, range 0.3; the diagonal is the marginal variance.
Omega <- build_omega(locs, "matern15", c(1.5, 0.3))
diag(Omega)
#>  [1] 1.5 1.5 1.5 1.5 1.5 1.5 1.5 1.5 1.5 1.5

# Cross-covariance between the 10 training and 3 test locations.
dim(build_omega_cross(locs, x_new, "matern15", c(1.5, 0.3)))
#> [1] 10  3

# A general Matern also takes a smoothness; an anisotropic kernel takes one
# parameter per column of locs.
Omega_nu   <- build_omega(locs, "matern_isotropic", c(1, 0.3, 1.5))
Omega_anis <- build_omega(locs, "sqexp_aniso", c(1, 2, 3))
```
