# What the functions return, and when they warn, if a probability cannot be computed
# or the solver for the tilting parameter does not converge.
#
# With the squared exponential kernel, this marginal variance and range give a
# numerically singular covariance matrix, so every factorization fails.
SINGULAR <- c(1e20, 10)

failing_data <- function(n = 40) sim_probit(n, seed = 2)

test_that("a failed computation gives NA with a warning, not a probability of 0", {
  d <- failing_data()
  xt <- rbind(c(0.5, 0.5), c(0.2, 0.8))
  expect_warning(
    p <- pred_prob(d$y, d$locs, xt, "sqexp", SINGULAR, m = 10,
                   n_samples = 240),
    "2 of 2 test locations")
  expect_identical(p$prob, c(NA_real_, NA_real_))
  expect_identical(p$rel_err, c(NA_real_, NA_real_))
})

test_that("a probability that rounds to 0 is 0, with an undefined relative error", {
  d <- sim_probit(60)
  expect_no_warning(
    p <- pred_prob(d$y, d$locs, c(0.5, 0.5), "matern15", c(1, 0.3), m = 20,
                   n_samples = 600, mean = 0, mean_new = -80))
  expect_identical(p$prob, 0)
  expect_identical(p$rel_err, NA_real_)
})

test_that("a failure at one test location leaves the others unchanged", {
  # The computation fails for a test location whose prior variance is smaller than
  # the variance explained by the training locations. Only the internal function
  # allows this.
  d <- sim_probit(40)
  xt <- rbind(c(0.5, 0.5), c(0.2, 0.8))
  Omega <- build_omega(d$locs, "matern15", c(1, 0.3))
  cross <- build_omega_cross(d$locs, xt, "matern15", c(1, 0.3))
  run <- function(cross) {
    set.seed(4)
    VeccProbit:::probit_predict(d$y, Omega, cross, c(1, 1), rep(0, 40),
                                c(0, 0), 10L, TRUE, 600L, 0L, 1L)
  }
  good <- run(cross)
  cross[, 2] <- 50 * cross[, 2]
  bad <- run(cross)
  expect_identical(bad$prob[1], good$prob[1])
  expect_identical(bad$prob[2], NA_real_)
  expect_identical(bad$rel_err[2], NA_real_)
})

test_that("a grid with no usable row returns NA instead of its first row", {
  d <- failing_data()
  grid <- rbind(SINGULAR, 2 * SINGULAR)
  expect_warning(
    est <- estimate_gp_params(d$y, d$locs, "sqexp", grid, m = 10,
                              n_samples = 240, seed = 1),
    "any grid point")
  expect_identical(est$best_index, NA_integer_)
  expect_true(all(is.na(est$best)))
  expect_identical(est$log_lik, c(-Inf, -Inf))

  expect_warning(
    res <- pred_prob_est_gp(d$y, d$locs, c(0.5, 0.5), "sqexp", grid, m = 10,
                            n_samples = 240),
    "any grid point")
  expect_identical(res$best_index, NA_integer_)
  expect_true(all(is.na(res$best)))
  expect_true(all(is.na(res$prob)))
})

test_that("an unusable grid row is skipped", {
  d <- failing_data()
  grid <- rbind(SINGULAR, c(1, 0.3))
  est <- estimate_gp_params(d$y, d$locs, "sqexp", grid, m = 10,
                            n_samples = 240, seed = 1)
  expect_identical(est$best_index, 2L)
  expect_identical(est$log_lik[1], -Inf)
})

test_that("a switch from VMET to VSOV is reported", {
  # The solver does not converge at this marginal variance.
  set.seed(1)
  n <- 400
  locs <- matrix(runif(2 * n), n, 2)
  y <- as.integer(runif(n) < pnorm(2 * sin(6 * locs[, 1])))
  hard <- c(1e6, 0.3)
  run <- function(method) {
    set.seed(9)
    pred_prob(y, locs, c(0.5, 0.5), "matern15", hard, m = 30, method = method,
              n_samples = 480)
  }
  expect_warning(vmet <- run("VMET"), "VSOV was used")
  expect_no_warning(vsov <- run("VSOV"))
  expect_identical(vmet, vsov)

  expect_warning(log_marginal_likelihood(y, locs, "matern15", hard, m = 30,
                                         n_samples = 480), "VSOV was used")
  grid <- rbind(c(1, 0.3), hard)
  count_warnings <- function(expr) {
    seen <- character()
    withCallingHandlers(expr, warning = function(w) {
      seen <<- c(seen, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
    seen
  }
  for (seen in list(
    count_warnings(estimate_gp_params(y, locs, "matern15", grid, m = 30,
                                      n_samples = 480, seed = 1)),
    count_warnings(pred_prob_est_gp(y, locs, c(0.5, 0.5), "matern15", grid,
                                    m = 30, n_samples = 480)))) {
    expect_length(seen, 1L)
    expect_match(seen, "1 of 2 grid points")
  }
})

test_that("x_new is checked in both prediction functions", {
  d <- sim_probit(30)
  for (bad in list(c(NA, 0.5), c(Inf, 0.5))) {
    expect_error(pred_prob(d$y, d$locs, bad, "matern15", c(1, 0.3), m = 5),
                 "missing or infinite")
    expect_error(pred_prob_est_gp(d$y, d$locs, bad, "matern15",
                                  rbind(c(1, 0.3)), m = 5),
                 "missing or infinite")
  }
})

test_that("the default m does not warn on a small data set, an explicit one does", {
  d <- sim_probit(30)
  expect_no_warning(pred_prob(d$y, d$locs, c(0.5, 0.5), "matern15", c(1, 0.3),
                              n_samples = 240))
  expect_warning(pred_prob(d$y, d$locs, c(0.5, 0.5), "matern15", c(1, 0.3),
                           m = 100, n_samples = 240), "m is larger than n")
  for (f in list(pred_prob, pred_prob_est_gp, estimate_gp_params,
                 log_marginal_likelihood))
    expect_identical(eval(formals(f)$m), 100L)
})

test_that("adding -Inf to a log-sum-exp leaves the sum unchanged", {
  lse <- VeccProbit:::log_sum_exp
  expect_equal(lse(c(-Inf, 1, 2)), log(exp(1) + exp(2)), tolerance = 1e-14)
  expect_equal(lse(c(1, -Inf, 2)), log(exp(1) + exp(2)), tolerance = 1e-14)
  expect_identical(lse(c(-Inf, -Inf)), -Inf)
  # Values whose exponentials underflow and overflow.
  expect_equal(lse(c(-2000, -2000)), -2000 + log(2), tolerance = 1e-14)
  expect_equal(lse(c(2000, 2000)), 2000 + log(2), tolerance = 1e-14)
})
