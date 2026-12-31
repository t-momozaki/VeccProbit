test_that("predictive probabilities lie strictly in (0, 1)", {
  d <- sim_probit(120)
  xt <- matrix(runif(10), 5, 2)
  p <- pred_prob(d$y, d$locs, xt, d$cov_name, d$cov_params, m = 30,
                 n_samples = 5000)
  expect_s3_class(p, "data.frame")
  expect_equal(nrow(p), 5)
  expect_true(all(p$prob > 0 & p$prob < 1))
  expect_true(all(p$rel_err >= 0))
})

test_that("a single test point may be passed as a vector", {
  d <- sim_probit(80)
  p <- pred_prob(d$y, d$locs, c(0.5, 0.5), d$cov_name, d$cov_params, m = 20,
                 n_samples = 3000)
  expect_equal(nrow(p), 1)
  expect_true(p$prob > 0 && p$prob < 1)
})

test_that("the ratio matches the exact MET value at small n", {
  skip_on_cran()
  skip_if_not_installed("TruncatedNormal")
  d <- sim_probit(90, seed = 3)
  xt <- matrix(runif(6), 3, 2)
  truth <- vapply(seq_len(nrow(xt)),
                  function(t) exact_pred(d$y, d$locs, xt[t, ], d$cov_name,
                                         d$cov_params),
                  numeric(1))
  set.seed(11)
  p <- pred_prob(d$y, d$locs, xt, d$cov_name, d$cov_params, m = 40,
                 n_samples = 30000)
  # m is a large fraction of n, so the approximation error is small.
  expect_lt(mean(abs(p$prob - truth)), 0.02)
})

test_that("the untilted VSOV ratio matches the exact MET value at small n", {
  skip_on_cran()
  skip_if_not_installed("TruncatedNormal")
  d <- sim_probit(90, seed = 3)
  xt <- matrix(runif(6), 3, 2)
  truth <- vapply(seq_len(nrow(xt)),
                  function(t) exact_pred(d$y, d$locs, xt[t, ], d$cov_name,
                                         d$cov_params),
                  numeric(1))
  set.seed(101)
  p <- pred_prob(d$y, d$locs, xt, d$cov_name, d$cov_params, m = 40,
                 method = "VSOV", n_samples = 60000)
  # The tolerance is larger because the Monte Carlo error of VSOV is larger.
  expect_lt(mean(abs(p$prob - truth)), 0.05)
  expect_true(all(p$prob > 0 & p$prob <= 1))
  expect_true(all(is.finite(p$rel_err)))
})

test_that("larger m reduces the error toward the exact value", {
  skip_on_cran()
  skip_if_not_installed("TruncatedNormal")
  d <- sim_probit(90, seed = 5)
  xt <- matrix(runif(4), 2, 2)
  truth <- vapply(seq_len(nrow(xt)),
                  function(t) exact_pred(d$y, d$locs, xt[t, ], d$cov_name,
                                         d$cov_params),
                  numeric(1))
  err <- function(m) {
    set.seed(1)
    mean(abs(pred_prob(d$y, d$locs, xt, d$cov_name, d$cov_params, m = m,
                       n_samples = 30000)$prob - truth))
  }
  expect_lt(err(40), err(5))
})

test_that("the marginal variance changes the predictions", {
  d <- sim_probit(100, cov_params = c(1, 0.3), seed = 7)
  xt <- matrix(runif(6), 3, 2)
  set.seed(1); p_lo <- pred_prob(d$y, d$locs, xt, "matern15", c(0.5, 0.3),
                                 m = 30, n_samples = 8000)$prob
  set.seed(1); p_hi <- pred_prob(d$y, d$locs, xt, "matern15", c(2.0, 0.3),
                                 m = 30, n_samples = 8000)$prob
  expect_gt(max(abs(p_hi - p_lo)), 0.01)
})
