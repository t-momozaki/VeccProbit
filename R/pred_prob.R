#' Predictive probabilities for a probit Gaussian process model
#'
#' Computes \eqn{P(y_{new} = 1 \mid y)} at one or more test locations for the
#' model \eqn{y_i \sim \mathrm{Bernoulli}(\Phi(f(x_i)))} with a
#' Gaussian process prior on \eqn{f}. The predictive probability is the ratio of
#' two multivariate normal probabilities (Cao, Durante and Genton, 2022),
#' evaluated with the Vecchia approximation of Cao and Katzfuss (2025).
#'
#' For fixed `m` and `n_samples`, the time and the memory of each call are linear in
#' \eqn{n}, except for the search for the conditioning sets. To predict at several
#' test locations, give them in one call, which takes less time than separate calls.
#'
#' `rel_err` measures the Monte Carlo error, not the approximation error, and it can
#' underestimate the Monte Carlo error when `n` or `sigma2` is large. The results
#' depend on random numbers; use [set.seed()] to reproduce them. To check the
#' results, repeat the call with different seeds. If the estimates differ, increase
#' `n_samples` or `m`.
#'
#' In our experiments, `"VMET"` had a smaller Monte Carlo error than `"VSOV"`, and the
#' reorderings `"fic"`, `"vecchia"` and `"univar"` did not consistently give smaller
#' errors than the other orderings.
#'
#' @param y Binary responses, 0/1 or logical, length n.
#' @param locs Training locations, an \eqn{n \times d} matrix or data frame. For
#'   \eqn{d = 1}, a vector of length n is also accepted.
#' @param x_new Test locations: a \eqn{d}-vector for a single point, or an
#'   \eqn{n_{test} \times d} matrix or data frame.
#' @param cov_name Covariance kernel; see [build_omega()] for the choices.
#' @param cov_params Covariance parameters, such as `c(sigma2, range)`, where
#'   `sigma2` is the marginal variance; see [build_omega()].
#' @param m Vecchia conditioning-set size (default 100). A larger `m` generally
#'   reduces the approximation error and increases the computation time. Increase
#'   `m` until the results stabilize; a larger `m` may be needed when the marginal
#'   variance `sigma2` is small. The approximation is exact when `m = n`. If `m` is
#'   larger than `n`, `m = n` is used.
#' @param method `"VMET"` (minimax exponential tilting, the default) or `"VSOV"`
#'   (separation of variables without tilting). For a comparison, see the Details of
#'   [pred_prob()].
#' @param reorder Ordering of the training locations. Each location is conditioned
#'   on at most `m` of the locations placed before it, so the approximation depends
#'   on the ordering.
#'   * `"random"` (the default): a random ordering.
#'   * `"none"`: the order of the rows of `locs`.
#'   * `"sumcoord"`: increasing sum of the coordinates.
#'   * `"fic"`, `"vecchia"`, `"univar"`: the reorderings described in Cao and
#'     Katzfuss (2025), based on the fully independent conditional approximation,
#'     the Vecchia approximation, and the exact covariance. They require more
#'     computation time when `n` or `m` is large, and `"univar"` also requires
#'     \eqn{O(n^2)} memory. For a comparison, see the Details of [pred_prob()].
#' @param n_samples Number of quasi-Monte Carlo points (default 30000). A larger
#'   value reduces the Monte Carlo error and increases the computation time.
#' @param n_threads Number of threads for the Monte Carlo sampling (default 1). The
#'   result does not depend on it. More than 12 threads give no further speedup, and
#'   the memory grows with the number of threads. Has no effect where R does not
#'   support OpenMP.
#' @param mean Prior mean of the Gaussian process at the training locations: a
#'   single number, or a vector of length n. Defaults to 0.
#' @param mean_new Prior mean at the test locations: a single number or a vector
#'   of length `nrow(x_new)`. Defaults to 0. If either mean is not 0, give both.
#' @return A data frame with one row per test location and columns `prob` (the
#'   predictive probability) and `rel_err` (its relative Monte Carlo standard
#'   error; see Details). If the probability cannot be
#'   computed at a test location, both are `NA` and a warning is given. `rel_err` is
#'   also `NA` when it cannot be computed, as when `prob` is 0.
#' @seealso [pred_prob_est_gp()] to estimate the hyperparameters and predict in one
#'   call, [build_omega()] for the covariance kernels, and
#'   `vignette("VeccProbit")` for an introduction.
#' @references
#' Cao, J., Durante, D. and Genton, M. G. (2022). Scalable computation of
#' predictive probabilities in probit models with Gaussian process priors.
#' \emph{Journal of Computational and Graphical Statistics}.
#'
#' Cao, J. and Katzfuss, M. (2025). Linear-cost Vecchia approximation of
#' multivariate normal probabilities. \emph{Journal of the American Statistical
#' Association}.
#' @examples
#' set.seed(1)
#' n <- 200
#' locs <- matrix(runif(n * 2), n, 2)
#' K <- build_omega(locs, "matern15", c(1, 0.3))
#' f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
#' y <- as.integer(runif(n) < pnorm(f))
#'
#' # One test location
#' pred_prob(y, locs, c(0.5, 0.5), "matern15", c(1, 0.3), m = 30)
#'
#' # Several test locations, one per row
#' x_new <- matrix(runif(6), 3, 2)
#' pred_prob(y, locs, x_new, "matern15", c(1, 0.3), m = 30)
#' @export
pred_prob <- function(y, locs, x_new, cov_name, cov_params,
                      m = 100L, method = c("VMET", "VSOV"),
                      reorder = c("random", "none", "sumcoord", "fic",
                                  "vecchia", "univar"),
                      n_samples = 30000L, n_threads = 1L,
                      mean = 0, mean_new = 0) {
  m_given <- !missing(m)
  method  <- match.arg(method)
  reorder <- match.arg(reorder)
  locs    <- as.matrix(locs)
  .check_inputs(y, locs, m, m_given, n_samples)
  x_new   <- .check_x_new(x_new, locs)

  kernel    <- .check_cov_name(cov_name)
  params    <- .split_cov_params(cov_params, kernel, ncol(locs))
  omega_new <- rep(params$sigma2, nrow(x_new))
  m_nn      <- as.integer(min(m, length(y)))
  n_threads <- as.integer(n_threads)
  mean_missing     <- missing(mean)
  mean_new_missing <- missing(mean_new)
  mean      <- .check_mean(mean, length(y), "mean")
  mean_new  <- .check_mean(mean_new, nrow(x_new), "mean_new")
  .check_both_means(mean, mean_new, mean_missing, mean_new_missing)

  train       <- .order_training(reorder, y, locs, mean)
  Omega_cross <- build_omega_cross(train$locs, x_new, cov_name, cov_params)

  res <- probit_predict_kernel(
    locs = train$locs, y = as.integer(train$y), cov_name = kernel, alpha = params$alpha,
    sigma2 = params$sigma2, Omega_cross = Omega_cross, omega_new = omega_new,
    mean = train$mean, mean_new = mean_new, m_nn = m_nn,
    tilt = (method == "VMET"), n_samples = as.integer(n_samples),
    reorder = .reorder_code(reorder), n_threads = n_threads)

  if (res$tilt_failed) .warn_tilt_failed()
  .warn_missing_prob(res$prob)

  data.frame(prob = as.numeric(res$prob), rel_err = as.numeric(res$rel_err))
}

#' Log marginal likelihood of a probit Gaussian process model
#'
#' Computes the log marginal likelihood
#' \eqn{\log p(y) = \log \Phi_n(D \xi;\, I + D \Omega D)}, where
#' \eqn{\Phi_n(\cdot;\, \Sigma)} is the cumulative distribution function of the
#' \eqn{n}-variate normal distribution with mean zero and covariance matrix
#' \eqn{\Sigma}, \eqn{D = \mathrm{diag}(2 y_i - 1)}, and \eqn{\xi} and \eqn{\Omega}
#' are the prior mean and covariance matrix at the training locations.
#'
#' The value depends on random numbers. To compare the values for different
#' parameters or covariance kernels, call [set.seed()] with the same value before
#' each call.
#'
#' If the prior mean is \eqn{z^\top \beta} for covariates \eqn{z} and \eqn{\beta} is
#' unknown, \eqn{\beta} can be estimated by maximizing this function, with the same
#' seed for every value of \eqn{\beta}.
#'
#' @inheritParams pred_prob
#' @return The estimated log marginal likelihood (a single number), or `-Inf` if it
#'   could not be computed.
#' @seealso [estimate_gp_params()], [pred_prob()]
#' @examples
#' set.seed(1)
#' n <- 100
#' locs <- matrix(runif(n * 2), n, 2)
#' K <- build_omega(locs, "matern15", c(1, 0.3))
#' f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
#' y <- as.integer(runif(n) < pnorm(f))
#'
#' log_marginal_likelihood(y, locs, "matern15", c(1, 0.3), m = 20,
#'                         n_samples = 5000)
#' @export
log_marginal_likelihood <- function(y, locs, cov_name, cov_params,
                                    m = 100L, method = c("VMET", "VSOV"),
                                    reorder = c("random", "none", "sumcoord", "fic",
                                                "vecchia", "univar"),
                                    n_samples = 30000L, n_threads = 1L,
                                    mean = 0) {
  m_given <- !missing(m)
  method  <- match.arg(method)
  reorder <- match.arg(reorder)
  locs    <- as.matrix(locs)
  .check_inputs(y, locs, m, m_given, n_samples)

  res <- .evaluate_log_lik(y, locs, cov_name, cov_params, m, method, reorder,
                           n_samples, n_threads, mean)
  if (res$tilt_failed) .warn_tilt_failed()
  res$log_lik
}

# The log marginal likelihood for y and locs that are already checked, as a list
# with log_lik and tilt_failed. It gives no warning, so that a grid search can give
# one for the whole grid.
.evaluate_log_lik <- function(y, locs, cov_name, cov_params, m, method, reorder,
                              n_samples, n_threads, mean) {
  n      <- length(y)
  kernel <- .check_cov_name(cov_name)
  params <- .split_cov_params(cov_params, kernel, ncol(locs))
  m_nn   <- as.integer(min(m, n - 1L))
  mean   <- .check_mean(mean, n, "mean")
  train  <- .order_training(reorder, y, locs, mean)

  probit_loglik_kernel(
    locs = train$locs, y = as.integer(train$y), cov_name = kernel, alpha = params$alpha,
    sigma2 = params$sigma2, mean = train$mean, m_nn = m_nn,
    tilt = (method == "VMET"), n_samples = as.integer(n_samples),
    reorder = .reorder_code(reorder), n_threads = as.integer(n_threads))
}

#' Estimate Gaussian process hyperparameters by grid search
#'
#' Computes the log marginal likelihood at each row of a grid of hyperparameters and
#' returns the row with the largest value.
#'
#' A different `seed` can select a different row; a larger `m` or `n_samples` makes
#' this less likely.
#'
#' @inheritParams pred_prob
#' @param cov_params_grid A matrix with one candidate parameter vector per row,
#'   each of the form accepted by `cov_params` in [pred_prob()]. See
#'   `vignette("VeccProbit")` for how to choose the candidates.
#' @param seed Optional integer seed for the random ordering and the quasi-Monte
#'   Carlo points. To compare `best_log_lik` between covariance kernels, use the
#'   same `seed`, `m` and `n_samples`.
#' @return A list with `best` (the best parameter row), `best_index`,
#'   `best_log_lik`, and `log_lik` (the value at every grid row, `-Inf` where it
#'   could not be computed). If all values of `log_lik` are `-Inf`, the other
#'   elements are `NA` and a warning is given.
#' @seealso [log_marginal_likelihood()], [pred_prob_est_gp()]
#' @examples
#' set.seed(1)
#' n <- 100
#' locs <- matrix(runif(n * 2), n, 2)
#' K <- build_omega(locs, "matern15", c(1, 0.3))
#' f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
#' y <- as.integer(runif(n) < pnorm(f))
#'
#' grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2), range = c(0.2, 0.4)))
#' est <- estimate_gp_params(y, locs, "matern15", grid, m = 20, n_samples = 3000)
#' est$best
#' @export
estimate_gp_params <- function(y, locs, cov_name, cov_params_grid,
                               m = 100L, method = c("VMET", "VSOV"),
                               reorder = c("random", "none", "sumcoord", "fic",
                                           "vecchia", "univar"),
                               n_samples = 30000L, n_threads = 1L,
                               mean = 0, seed = NULL) {
  m_given <- !missing(m)
  method  <- match.arg(method)
  reorder <- match.arg(reorder)
  locs    <- as.matrix(locs)
  cov_params_grid <- .check_grid(cov_params_grid)
  .check_inputs(y, locs, m, m_given, n_samples)

  if (is.null(seed)) seed <- sample.int(.Machine$integer.max, 1L)
  # The search calls set.seed(). Restore the state of the random number generator on
  # exit, so that random numbers drawn after this call do not depend on the seed.
  rng_state <- get0(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(.restore_rng(rng_state))

  # The same seed at every row gives the same quasi-Monte Carlo points, which
  # reduces the Monte Carlo error of the differences between rows. With reorder =
  # "random" it also gives the same ordering.
  evaluations <- lapply(seq_len(nrow(cov_params_grid)), function(g) {
    set.seed(seed)
    .evaluate_log_lik(y, locs, cov_name, cov_params_grid[g, ], m, method, reorder,
                      n_samples, n_threads, mean)
  })
  log_lik       <- vapply(evaluations, `[[`, numeric(1), "log_lik")
  n_tilt_failed <- sum(vapply(evaluations, `[[`, logical(1), "tilt_failed"))
  .warn_tilt_failed_on_grid(n_tilt_failed, length(log_lik))

  best_index <- .best_grid_index(log_lik)
  list(best = cov_params_grid[best_index, ], best_index = best_index,
       best_log_lik = log_lik[best_index], log_lik = log_lik)
}

#' Estimate hyperparameters and predict in one call
#'
#' Runs the grid search of [estimate_gp_params()] and then predicts at the
#' selected hyperparameters.
#'
#' With an anisotropic kernel, or with `reorder = "fic"`, `"vecchia"` or `"univar"`,
#' the result can depend on which row of the grid comes first, because the ordering
#' and the conditioning sets are chosen at the first row and reused for the other rows
#' and the prediction. To choose them for each row, use [estimate_gp_params()]
#' followed by [pred_prob()].
#'
#' The results depend on random numbers, and `rel_err` can underestimate the Monte
#' Carlo error; see the Details of [pred_prob()].
#'
#' @inheritParams pred_prob
#' @param cov_params_grid A matrix with one candidate parameter vector per row,
#'   each of the form accepted by `cov_params` in [pred_prob()]. See
#'   `vignette("VeccProbit")` for how to choose the candidates.
#' @return A list with `prob` and `rel_err` (one per test location, `NA` as in
#'   [pred_prob()] where the probability could not be computed), `best` (the
#'   selected parameter row), `best_index`, `best_log_lik`, and `log_lik` (the
#'   value at every grid row, `-Inf` where it could not be computed). If all
#'   values of `log_lik` are `-Inf`, the other elements are `NA` and a warning is
#'   given.
#' @seealso [pred_prob()], [estimate_gp_params()]
#' @examples
#' set.seed(1)
#' n <- 150
#' locs <- matrix(runif(n * 2), n, 2)
#' K <- build_omega(locs, "matern15", c(1, 0.3))
#' f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
#' y <- as.integer(runif(n) < pnorm(f))
#' x_new <- matrix(runif(6), 3, 2)
#'
#' grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2), range = c(0.2, 0.4)))
#' res <- pred_prob_est_gp(y, locs, x_new, "matern15", grid, m = 20,
#'                         n_samples = 3000)
#' res$best
#' res$prob
#' @export
pred_prob_est_gp <- function(y, locs, x_new, cov_name, cov_params_grid,
                             m = 100L, method = c("VMET", "VSOV"),
                             reorder = c("random", "none", "sumcoord", "fic",
                                         "vecchia", "univar"),
                             n_samples = 30000L, n_threads = 1L,
                             mean = 0, mean_new = 0) {
  m_given <- !missing(m)
  method  <- match.arg(method)
  reorder <- match.arg(reorder)
  locs    <- as.matrix(locs)
  cov_params_grid <- .check_grid(cov_params_grid)
  .check_inputs(y, locs, m, m_given, n_samples)
  x_new   <- .check_x_new(x_new, locs)

  kernel <- .check_cov_name(cov_name)
  # Check every row before the search, which can take a long time.
  for (g in seq_len(nrow(cov_params_grid)))
    .split_cov_params(cov_params_grid[g, ], kernel, ncol(locs))

  mean_missing     <- missing(mean)
  mean_new_missing <- missing(mean_new)
  mean     <- .check_mean(mean, length(y), "mean")
  mean_new <- .check_mean(mean_new, nrow(x_new), "mean_new")
  .check_both_means(mean, mean_new, mean_missing, mean_new_missing)
  train    <- .order_training(reorder, y, locs, mean)

  res <- probit_estimate_and_predict_kernel(
    locs = train$locs, y = as.integer(train$y), x_new = x_new, cov_name = kernel,
    cov_params_grid = cov_params_grid, mean = train$mean, mean_new = mean_new,
    m_nn = as.integer(min(m, length(y))), tilt = (method == "VMET"),
    n_samples = as.integer(n_samples), reorder = .reorder_code(reorder),
    n_threads = as.integer(n_threads))

  .warn_tilt_failed_on_grid(res$n_tilt_failed, length(res$log_lik))
  best_index <- .best_grid_index(res$log_lik)
  if (!is.na(best_index)) .warn_missing_prob(res$prob)

  list(prob = as.numeric(res$prob), rel_err = as.numeric(res$rel_err),
       best = cov_params_grid[best_index, ], best_index = best_index,
       best_log_lik = res$log_lik[best_index],
       log_lik = as.numeric(res$log_lik))
}

# ---- internal helpers ------------------------------------------------------

# Reorder the training locations if the ordering does not depend on the covariance.
# Otherwise the C++ code reorders them.
.order_training <- function(reorder, y, locs, mean) {
  ord <- switch(reorder,
                random   = sample.int(nrow(locs)),
                sumcoord = order(rowSums(locs)),
                seq_len(nrow(locs)))
  list(y = y[ord], locs = locs[ord, , drop = FALSE], mean = mean[ord])
}

# Restore .Random.seed to a saved value, or remove it if state is NULL.
.restore_rng <- function(state) {
  if (!is.null(state)) {
    assign(".Random.seed", state, envir = globalenv())
  } else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
    rm(".Random.seed", envir = globalenv())
  }
}

# The code of the ordering in C++. "random" and "sumcoord" are applied by
# .order_training().
.reorder_code <- function(reorder) {
  switch(reorder, random = 0L, none = 0L, sumcoord = 0L,
         fic = 1L, vecchia = 2L, univar = 3L)
}

# The row with the largest value, or NA with a warning if no value was computed.
.best_grid_index <- function(log_lik) {
  if (any(is.finite(log_lik))) return(which.max(log_lik))
  warning("The marginal likelihood could not be computed at any grid point; ",
          "returning NA. The covariance matrix may be numerically singular; ",
          "try a different grid.", call. = FALSE)
  NA_integer_
}

.warn_missing_prob <- function(prob) {
  n_missing <- sum(is.na(prob))
  if (n_missing > 0L)
    warning("The predictive probability could not be computed at ", n_missing,
            " of ", length(prob), " test locations; returning NA. The covariance ",
            "matrix may be numerically singular, or the prior mean too large in ",
            "absolute value; check the covariance parameters and the mean.",
            call. = FALSE)
}

.warn_tilt_failed <- function() {
  warning("The solver for the tilting parameter did not converge, so VSOV was ",
          "used. Its Monte Carlo error can be larger; consider increasing ",
          "n_samples.", call. = FALSE)
}

.warn_tilt_failed_on_grid <- function(n_failed, n_grid) {
  if (n_failed > 0L)
    warning("The solver for the tilting parameter did not converge at ", n_failed,
            " of ", n_grid, " grid points, so VSOV was used there. Its Monte ",
            "Carlo error can be larger; consider increasing n_samples.",
            call. = FALSE)
}

# The test locations as a matrix. A vector is one location.
.check_x_new <- function(x_new, locs) {
  x_new <- .check_locs(x_new, "x_new")
  if (ncol(x_new) != ncol(locs))
    stop("x_new must have the same number of columns as locs (", ncol(x_new),
         " vs ", ncol(locs), ").", call. = FALSE)
  # Columns are matched by position, not by name.
  if (!is.null(colnames(x_new)) && setequal(colnames(x_new), colnames(locs)) &&
      !identical(colnames(x_new), colnames(locs)))
    stop("The columns of x_new must be in the same order as those of locs.",
         call. = FALSE)
  x_new
}

# The prior mean as a vector of length len. A single number is repeated.
.check_mean <- function(mean, len, what) {
  mean <- as.numeric(mean)
  if (length(mean) == 1L) mean <- rep(mean, len)
  if (length(mean) != len)
    stop(what, " must be a single number or have length ", len, " (got ",
         length(mean), ").", call. = FALSE)
  if (anyNA(mean) || any(!is.finite(mean)))
    stop(what, " must not contain missing or infinite values.", call. = FALSE)
  mean
}

.check_both_means <- function(mean, mean_new, mean_missing, mean_new_missing) {
  if ((mean_new_missing && any(mean != 0)) || (mean_missing && any(mean_new != 0)))
    stop("Give both mean (at the training locations) and mean_new (at the test ",
         "locations) when the prior mean is not 0.", call. = FALSE)
}

# The grid as a matrix with one candidate per row.
.check_grid <- function(cov_params_grid) {
  if (length(dim(cov_params_grid)) != 2L || nrow(cov_params_grid) < 1L)
    stop("cov_params_grid must be a matrix with one candidate parameter vector per ",
         "row and at least one row.", call. = FALSE)
  as.matrix(cov_params_grid)
}

# m_given: whether m was given. The default m may be larger than n without a
# warning.
.check_inputs <- function(y, locs, m, m_given, n_samples) {
  if (!is.matrix(locs) || !is.numeric(locs))
    stop("locs must be a numeric matrix.", call. = FALSE)
  if (anyNA(locs) || any(!is.finite(locs)))
    stop("locs must not contain missing or infinite values.", call. = FALSE)
  if (is.factor(y))
    stop("y must be 0/1 or logical, not a factor. Convert it with, for example, ",
         "as.integer(y == \"1\"), where \"1\" is the level to be coded as 1.",
         call. = FALSE)
  n <- length(y)
  if (n == 0L) stop("y must be non-empty.", call. = FALSE)
  if (n < 2L)
    stop("At least two training observations are required (n = ", n, ").",
         call. = FALSE)
  if (nrow(locs) != n)
    stop("locs must have one row per element of y (", nrow(locs), " vs ", n,
         ").", call. = FALSE)
  if (!all(y %in% c(0L, 1L)))
    stop("y must contain only 0 and 1.", call. = FALSE)
  if (length(unique(y)) < 2L)
    warning("y is constant; predictions may be uninformative.", call. = FALSE)
  if (!is.numeric(m) || length(m) != 1L || is.na(m) || m < 1)
    stop("m must be a single number, at least 1.", call. = FALSE)
  if (!is.numeric(n_samples) || length(n_samples) != 1L || is.na(n_samples) ||
      n_samples < 1 || n_samples > .Machine$integer.max)
    stop("n_samples must be a single number between 1 and ", .Machine$integer.max,
         ".", call. = FALSE)
  if (m_given && m > n)
    warning("m is larger than n; m = n is used.", call. = FALSE)
  invisible(TRUE)
}
