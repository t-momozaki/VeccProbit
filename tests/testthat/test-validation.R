test_that("input validation rejects malformed arguments", {
  d <- sim_probit(30)
  x1 <- c(0.5, 0.5)
  # m < n, so that the warning about m is not given.
  expect_error(
    pred_prob(c(0, 1, 2), d$locs[1:3, ], x1, "matern15", c(1, 0.3), m = 2L),
    "0 and 1")
  expect_error(
    pred_prob(d$y[1:5], d$locs, x1, "matern15", c(1, 0.3), m = 5L),
    "one row per element")
  expect_error(
    pred_prob(d$y, d$locs, x1, "matern15", c(-1, 0.3), m = 5L),
    "positive")
  expect_error(
    pred_prob(d$y, d$locs, x1, "not_a_kernel", c(1, 0.3), m = 5L),
    "cov_name must be one of")
  expect_error(
    pred_prob(d$y, d$locs, c(0.5, 0.5, 0.5), "matern15", c(1, 0.3), m = 5L),
    "same number of columns")
  expect_error(
    pred_prob(d$y, d$locs, x1, "matern15", 0.3, m = 5L),
    "c\\(sigma2")
})

test_that("malformed cov_params are rejected before reaching the kernel", {
  locs <- matrix(runif(60), 30, 2)
  expect_error(build_omega(locs, "matern_isotropic", c(1, 0.3)),
               "needs 2 correlation parameters")     # smoothness omitted
  expect_error(build_omega(locs, "sqexp_aniso", c(1, 0.5)),
               "needs 2 correlation parameters")     # one scale for two columns
  expect_error(build_omega(locs, "matern_anisotropic", c(1, 0.3, 0.3)),
               "needs 3 correlation parameters")
  expect_error(build_omega(locs, "matern15", c(1, -0.3)), "positive and finite")
  expect_error(build_omega(locs, "matern15", c(1, NA)), "positive and finite")

  expect_equal(dim(build_omega(locs, "matern_isotropic", c(1, 0.3, 1.5))), c(30, 30))
  expect_equal(dim(build_omega(locs, "sqexp_aniso", c(1, 2, 3))), c(30, 30))
  expect_equal(dim(build_omega(locs, "matern_anisotropic", c(1, .3, .3, 1.5))),
               c(30, 30))
})

test_that("mismatched or degenerate geometry is rejected", {
  locs <- matrix(runif(60), 30, 2)
  y <- rbinom(30, 1, 0.5)
  expect_error(build_omega_cross(locs, matrix(runif(10), 10, 1), "matern15",
                                 c(1, 0.3)),
               "same number of columns")
  expect_error(build_omega(rbind(locs[-1, ], c(NA, 0.5)), "matern15", c(1, 0.3)),
               "missing or infinite")
  expect_error(pred_prob(y[1], locs[1, , drop = FALSE], c(0.5, 0.5), "matern15",
                         c(1, 0.3), m = 1L),
               "At least two training observations")
})

test_that("build_omega and build_omega_cross have the right shapes", {
  locs <- matrix(runif(20), 10, 2)
  xt <- matrix(runif(6), 3, 2)
  K <- build_omega(locs, "matern15", c(1.5, 0.3))
  expect_equal(dim(K), c(10, 10))
  expect_true(isSymmetric(K))
  expect_equal(diag(K), rep(1.5, 10))
  Kc <- build_omega_cross(locs, xt, "matern15", c(1.5, 0.3))
  expect_equal(dim(Kc), c(10, 3))
})

test_that("a warning is given when m is larger than n", {
  d <- sim_probit(20)
  expect_warning(
    pred_prob(d$y, d$locs, c(0.5, 0.5), "matern15", c(1, 0.3), m = 50,
              n_samples = 2000),
    "m is larger than n")
})

test_that("a non-positive-definite covariance is reported, not silently accepted", {
  # An indefinite matrix, with eigenvalues 3 and -1.
  Sig <- matrix(c(1, 2, 2, 1), 2, 2)
  r <- VeccProbit:::vecc_pmvn(c(-Inf, -Inf), c(0, 0), Sig, m_nn = 1L,
                              tilt = TRUE, n_samples = 1000L, reorder = 0L)
  expect_false(r$ok)
})

# as.integer() would turn the levels "0" and "1" into 1 and 2.
test_that("a factor response is rejected and a logical one is used as 0/1", {
  d    <- sim_probit(30)
  x1   <- c(0.5, 0.5)
  grid <- rbind(c(1, 0.2), c(1, 0.3))
  y_f  <- factor(d$y)
  expect_error(pred_prob(y_f, d$locs, x1, "matern15", c(1, 0.3), m = 5L), "factor")
  expect_error(log_marginal_likelihood(y_f, d$locs, "matern15", c(1, 0.3), m = 5L),
               "factor")
  expect_error(estimate_gp_params(y_f, d$locs, "matern15", grid, m = 5L), "factor")
  expect_error(pred_prob_est_gp(y_f, d$locs, x1, "matern15", grid, m = 5L), "factor")

  fit <- function(y) {
    set.seed(3)
    pred_prob(y, d$locs, x1, "matern15", c(1, 0.3), m = 5L, n_samples = 600)
  }
  expect_identical(fit(d$y == 1), fit(d$y))
})

test_that("m and n_samples must be usable counts", {
  d    <- sim_probit(30)
  x1   <- c(0.5, 0.5)
  grid <- rbind(c(1, 0.2), c(1, 0.3))
  for (bad in list(0, -5, NA, 1e10, "600", c(600, 1200))) {
    expect_error(pred_prob(d$y, d$locs, x1, "matern15", c(1, 0.3), m = 5L,
                           n_samples = bad), "n_samples must be")
    expect_error(log_marginal_likelihood(d$y, d$locs, "matern15", c(1, 0.3), m = 5L,
                                         n_samples = bad), "n_samples must be")
    expect_error(estimate_gp_params(d$y, d$locs, "matern15", grid, m = 5L,
                                    n_samples = bad), "n_samples must be")
    expect_error(pred_prob_est_gp(d$y, d$locs, x1, "matern15", grid, m = 5L,
                                  n_samples = bad), "n_samples must be")
  }
  for (bad in list(0, NA, "5", c(5, 10)))
    expect_error(pred_prob(d$y, d$locs, x1, "matern15", c(1, 0.3), m = bad),
                 "m must be")
})

test_that("a non-zero mean needs both mean and mean_new", {
  d    <- sim_probit(30)
  x1   <- c(0.5, 0.5)
  grid <- rbind(c(1, 0.2), c(1, 0.3))
  expect_error(pred_prob(d$y, d$locs, x1, "matern15", c(1, 0.3), m = 5L,
                         mean = d$locs[, 1]), "mean_new")
  expect_error(pred_prob(d$y, d$locs, x1, "matern15", c(1, 0.3), m = 5L,
                         mean_new = 1), "Give both")
  expect_error(pred_prob_est_gp(d$y, d$locs, x1, "matern15", grid, m = 5L,
                                mean = 1), "mean_new")
  # The means may be omitted or given as 0.
  expect_no_error(pred_prob(d$y, d$locs, x1, "matern15", c(1, 0.3), m = 5L,
                            n_samples = 600, mean = 0))
  expect_no_error(pred_prob(d$y, d$locs, x1, "matern15", c(1, 0.3), m = 5L,
                            n_samples = 600, mean = 1, mean_new = 0))
})

test_that("named parameters and columns must be in the expected order", {
  d    <- sim_probit(30)
  x    <- matrix(c(0.5, 0.2), 1, 2)
  grid <- cbind(range = c(0.2, 0.3), sigma2 = 1)
  expect_error(pred_prob(d$y, d$locs, x, "matern15", c(range = 0.3, sigma2 = 1),
                         m = 5L), "order")
  expect_error(estimate_gp_params(d$y, d$locs, "matern15", grid, m = 5L), "order")
  expect_error(pred_prob_est_gp(d$y, d$locs, x, "matern15", grid, m = 5L), "order")
  expect_error(build_omega(d$locs, "matern_isotropic",
                           c(sigma2 = 1, smoothness = 1, range = 0.3)), "order")
  expect_error(build_omega(d$locs, "matern_anisotropic",
                           c(sigma2 = 1, range_2 = 0.3, range_1 = 0.2, smoothness = 1)),
               "order")
  # Names that are correct or unknown are accepted.
  expect_identical(build_omega(d$locs, "matern15", c(sigma2 = 1, range = 0.3)),
                   build_omega(d$locs, "matern15", c(1, 0.3)))
  expect_identical(build_omega(d$locs, "matern15", c(variance = 1, phi = 0.3)),
                   build_omega(d$locs, "matern15", c(1, 0.3)))

  locs <- d$locs
  colnames(locs) <- c("lon", "lat")
  swapped <- x[, 2:1, drop = FALSE]
  colnames(swapped) <- c("lat", "lon")
  expect_error(pred_prob(d$y, locs, swapped, "matern15", c(1, 0.3), m = 5L), "order")
  expect_error(build_omega_cross(locs, swapped, "matern15", c(1, 0.3)), "order")
  colnames(swapped) <- c("a", "b")
  expect_no_error(build_omega_cross(locs, swapped, "matern15", c(1, 0.3)))
})

test_that("the grid must be a matrix with at least one row", {
  d  <- sim_probit(30)
  x1 <- c(0.5, 0.5)
  for (bad in list(c(1, 0.3), matrix(0, 0, 2))) {
    expect_error(estimate_gp_params(d$y, d$locs, "matern15", bad, m = 5L),
                 "one candidate")
    expect_error(pred_prob_est_gp(d$y, d$locs, x1, "matern15", bad, m = 5L),
                 "one candidate")
  }
})

test_that("a vector of locations is n locations in one dimension", {
  s     <- seq(0, 1, length.out = 10)
  x_new <- matrix(c(0.25, 0.7))
  expect_identical(build_omega(s, "matern15", c(1, 0.3)),
                   build_omega(matrix(s), "matern15", c(1, 0.3)))
  expect_identical(build_omega_cross(s, x_new, "matern15", c(1, 0.3)),
                   build_omega_cross(matrix(s), x_new, "matern15", c(1, 0.3)))
  y <- rep(0:1, 5)
  set.seed(1)
  p <- pred_prob(y, s, x_new, "matern15", c(1, 0.3), m = 5L, n_samples = 600L)
  set.seed(1)
  expect_identical(p, pred_prob(y, matrix(s), x_new, "matern15", c(1, 0.3), m = 5L,
                                n_samples = 600L))
})
