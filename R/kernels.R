.kernel_names <- c("matern05", "exponential", "matern15", "matern25", "sqexp",
                   "sqexp_aniso", "matern_isotropic", "matern_anisotropic")

# The largest smoothness accepted by the general Matern kernels.
.max_smoothness <- 100

# The number of correlation parameters of each kernel for d-dimensional locations.
.n_alpha <- function(cov_name, d) {
  switch(cov_name,
         matern05 = 1L, matern15 = 1L, matern25 = 1L, sqexp = 1L,
         matern_isotropic   = 2L,
         sqexp_aniso        = as.integer(d),
         matern_anisotropic = as.integer(d) + 1L)
}

# The names of the parameters in the order of cov_params.
.param_names <- function(cov_name, d) {
  c("sigma2",
    switch(cov_name,
           matern_isotropic   = c("range", "smoothness"),
           sqexp_aniso        = paste0("a_", seq_len(d)),
           matern_anisotropic = c(paste0("range_", seq_len(d)), "smoothness"),
           "range"))
}

# Split cov_params into the marginal variance and the correlation parameters. The
# C++ code does not check their number, so it is checked here.
.split_cov_params <- function(cov_params, cov_name, d) {
  given_names <- names(cov_params)
  cov_params  <- as.numeric(cov_params)
  if (length(cov_params) < 2L)
    stop("cov_params must be c(sigma2, <correlation parameters>).", call. = FALSE)
  sigma2 <- cov_params[1L]
  if (!is.finite(sigma2) || sigma2 <= 0)
    stop("The marginal variance (cov_params[1]) must be a positive number.",
         call. = FALSE)

  alpha <- cov_params[-1L]
  need  <- .n_alpha(cov_name, d)
  if (length(alpha) != need)
    stop(sprintf(
      "'%s' with %d-column locations needs %d correlation parameter%s, so cov_params must have length %d; got %d.",
      cov_name, d, need, if (need == 1L) "" else "s", need + 1L,
      length(cov_params)), call. = FALSE)
  # Parameters are read by position. If they have the names of the kernel's
  # parameters, the order must agree.
  position <- match(given_names, .param_names(cov_name, d))
  if (any(position != seq_along(position), na.rm = TRUE))
    stop("The parameters of '", cov_name, "' must be in the order ",
         paste(.param_names(cov_name, d), collapse = ", "), ".", call. = FALSE)
  if (anyNA(alpha) || any(!is.finite(alpha)) || any(alpha <= 0))
    stop("All correlation parameters must be positive and finite.", call. = FALSE)
  # The computation can overflow for larger values (src/kernels.cpp).
  if (cov_name %in% c("matern_isotropic", "matern_anisotropic") &&
      alpha[need] > .max_smoothness)
    stop("The smoothness must be at most ", .max_smoothness, " (got ",
         alpha[need], "). For a smoother function, use \"sqexp\" or ",
         "\"sqexp_aniso\".", call. = FALSE)

  list(sigma2 = sigma2, alpha = alpha)
}

.check_cov_name <- function(cov_name) {
  if (length(cov_name) != 1L || !cov_name %in% .kernel_names)
    stop("cov_name must be one of: ", paste(.kernel_names, collapse = ", "), ".",
         call. = FALSE)
  if (cov_name == "exponential") "matern05" else cov_name
}

#' Gaussian process covariance and cross-covariance
#'
#' Build the GP covariance matrix, or the cross-covariance between training and
#' test locations, for a chosen kernel. These functions are only needed to simulate
#' data or to inspect a covariance matrix; the other functions compute the covariances
#' from the locations.
#'
#' The covariance is the marginal variance `sigma2` times a correlation.
#' `cov_params` always begins with `sigma2`, followed by the correlation parameters
#' of the kernel. In the table, \eqn{r} is the Euclidean distance between two
#' locations divided by `range`:
#' \tabular{lll}{
#'   **`cov_name`** \tab **`cov_params`** \tab **Correlation** \cr
#'   `"matern05"`, `"exponential"` \tab `c(sigma2, range)` \tab
#'     \eqn{\exp(-r)} \cr
#'   `"matern15"` \tab `c(sigma2, range)` \tab \eqn{(1 + r)\exp(-r)} \cr
#'   `"matern25"` \tab `c(sigma2, range)` \tab
#'     \eqn{(1 + r + r^2/3)\exp(-r)} \cr
#'   `"sqexp"` \tab `c(sigma2, range)` \tab \eqn{\exp(-r^2/2)} \cr
#'   `"sqexp_aniso"` \tab `c(sigma2, a_1, ..., a_d)` \tab
#'     \eqn{\exp\{-\sum_k a_k^2 (x_k - x'_k)^2\}} \cr
#'   `"matern_isotropic"` \tab `c(sigma2, range, smoothness)` \tab
#'     \eqn{2^{1-\nu} \Gamma(\nu)^{-1} r^\nu K_\nu(r)} \cr
#'   `"matern_anisotropic"` \tab `c(sigma2, range_1, ..., range_d, smoothness)`
#'     \tab the same, with \eqn{r} as below
#' }
#' For `"matern_anisotropic"`, \eqn{r^2 = \sum_k (x_k - x'_k)^2 / range_k^2}. Here
#' \eqn{\nu} is the smoothness, at most 100, and \eqn{K_\nu} is the modified Bessel
#' function of the second kind. In `"sqexp_aniso"`, `a_k` multiplies coordinate
#' \eqn{k}, so a larger `a_k` gives a faster decay.
#'
#' The Matern kernels do not include the factor \eqn{\sqrt{2\nu}} that is common in
#' other parameterizations: `range` here is the length scale of those
#' parameterizations divided by \eqn{\sqrt{2\nu}}.
#'
#' The effective range, the distance at which the correlation drops to 0.05, is
#' about 3.0 times `range` for `"matern05"`, 4.7 times for `"matern15"`, 5.9 times for
#' `"matern25"`, and 2.4 times for `"sqexp"`.
#'
#' @param locs Training locations, an \eqn{n \times d} matrix or data frame. For
#'   \eqn{d = 1}, a vector of length n is also accepted.
#' @param x_new Test locations: a \eqn{d}-vector for a single point, or an
#'   \eqn{n_{test} \times d} matrix or data frame.
#' @param cov_name Kernel name (see Details).
#' @param cov_params Numeric vector `c(sigma2, ...)` (see Details).
#' @return `build_omega()` returns the \eqn{n \times n} covariance matrix;
#'   `build_omega_cross()` returns the \eqn{n \times n_{test}} cross-covariance.
#' @examples
#' locs  <- matrix(runif(20), 10, 2)
#' x_new <- matrix(runif(6), 3, 2)
#'
#' # Marginal variance 1.5, range 0.3; the diagonal is the marginal variance.
#' Omega <- build_omega(locs, "matern15", c(1.5, 0.3))
#' diag(Omega)
#'
#' # Cross-covariance between the 10 training and 3 test locations.
#' dim(build_omega_cross(locs, x_new, "matern15", c(1.5, 0.3)))
#'
#' # A general Matern also takes a smoothness; an anisotropic kernel takes one
#' # parameter per column of locs.
#' Omega_nu   <- build_omega(locs, "matern_isotropic", c(1, 0.3, 1.5))
#' Omega_anis <- build_omega(locs, "sqexp_aniso", c(1, 2, 3))
#' @export
build_omega <- function(locs, cov_name, cov_params) {
  locs   <- .check_locs(as.matrix(locs))
  kernel <- .check_cov_name(cov_name)
  params <- .split_cov_params(cov_params, kernel, ncol(locs))
  params$sigma2 * compute_omega_r(locs, params$alpha, kernel)
}

#' @rdname build_omega
#' @export
build_omega_cross <- function(locs, x_new, cov_name, cov_params) {
  locs   <- .check_locs(as.matrix(locs))
  x_new  <- .check_x_new(x_new, locs)
  kernel <- .check_cov_name(cov_name)
  params <- .split_cov_params(cov_params, kernel, ncol(locs))
  params$sigma2 * compute_omega_cross_r(locs, x_new, params$alpha, kernel)
}

# Convert to a numeric matrix and check the values. A vector is one location, so a
# caller for which it is a column of locations applies as.matrix() first.
.check_locs <- function(x, what = "locs") {
  if (is.null(dim(x))) x <- matrix(x, nrow = 1)
  x <- as.matrix(x)
  if (!is.numeric(x) || anyNA(x) || any(!is.finite(x)))
    stop(what, " must be a numeric matrix with no missing or infinite values.",
         call. = FALSE)
  if (ncol(x) < 1L || nrow(x) < 1L)
    stop(what, " must have at least one row and one column.", call. = FALSE)
  x
}
