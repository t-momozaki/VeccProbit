# The prior mean, and the grid search with and without prediction.

test_that("a non-zero prior mean matches the exact ratio", {
  skip_on_cran()
  skip_if_not_installed("TruncatedNormal")
  set.seed(4)
  n <- 100
  locs <- matrix(runif(n * 2), n, 2)
  Omega <- build_omega(locs, "matern15", c(1, 0.3))
  xi     <- 0.8 * locs[, 1] - 0.5
  x_new  <- matrix(runif(4), 2, 2)
  xi_new <- 0.8 * x_new[, 1] - 0.5
  f <- as.numeric(xi + t(chol(Omega + diag(1e-8, n))) %*% rnorm(n))
  y <- as.integer(runif(n) < pnorm(f))

  sym <- function(A) { A <- (A + t(A)) / 2; dimnames(A) <- NULL; A }
  oc <- build_omega_cross(locs, x_new, "matern15", c(1, 0.3))
  D  <- 2 * y - 1
  ld <- log(as.numeric(TruncatedNormal::pmvnorm(
    rep(0, n), sym(diag(n) + outer(D, D) * Omega),
    lb = rep(-Inf, n), ub = D * xi, B = 1e5)))
  truth <- vapply(seq_len(2), function(t) {
    Om <- rbind(cbind(Omega, oc[, t]), c(oc[, t], 1))
    Ds <- c(D, 1)
    ln <- log(as.numeric(TruncatedNormal::pmvnorm(
      rep(0, n + 1), sym(diag(n + 1) + outer(Ds, Ds) * Om),
      lb = rep(-Inf, n + 1), ub = c(D * xi, xi_new[t]), B = 1e5)))
    exp(ln - ld)
  }, numeric(1))

  set.seed(9)
  p <- pred_prob(y, locs, x_new, "matern15", c(1, 0.3), m = n - 1L,
                 n_samples = 30000, mean = xi, mean_new = xi_new)
  expect_lt(mean(abs(p$prob - truth)), 0.01)
  expect_true(all(p$prob > 0 & p$prob < 1))
})

test_that("mean = 0 reproduces the zero-mean default exactly", {
  d <- sim_probit(80, seed = 2)
  xt <- matrix(runif(4), 2, 2)
  set.seed(3); a <- pred_prob(d$y, d$locs, xt, "matern15", c(1, 0.3), m = 20,
                              n_samples = 4000)
  set.seed(3); b <- pred_prob(d$y, d$locs, xt, "matern15", c(1, 0.3), m = 20,
                              n_samples = 4000, mean = 0, mean_new = 0)
  expect_identical(a$prob, b$prob)
})

test_that("the mean is validated", {
  d <- sim_probit(30, seed = 1)
  expect_error(pred_prob(d$y, d$locs, c(0.5, 0.5), "matern15", c(1, 0.3),
                         m = 5L, mean = rep(0, 5)),
               "length 30")
  expect_error(pred_prob(d$y, d$locs, c(0.5, 0.5), "matern15", c(1, 0.3),
                         m = 5L, mean = NA),
               "missing or infinite")
})

test_that("the integrated grid search agrees with running the stages apart", {
  d <- sim_probit(100, seed = 6)
  xt <- matrix(runif(6), 3, 2)
  grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2), range = c(0.2, 0.4)))

  # With the same seed, the two searches use the same points.
  set.seed(5)
  one <- pred_prob_est_gp(d$y, d$locs, xt, "matern15", grid, m = 20,
                          n_samples = 4000, reorder = "none")
  two <- estimate_gp_params(d$y, d$locs, "matern15", grid, m = 20,
                            n_samples = 4000, reorder = "none", seed = 5)

  expect_equal(one$log_lik, two$log_lik)
  expect_identical(one$best_index, two$best_index)
  expect_equal(one$best, two$best)
  expect_length(one$log_lik, nrow(grid))
  expect_true(all(one$prob > 0 & one$prob < 1))
  expect_length(one$prob, 3)
})

test_that("the integrated prediction draws its own points", {
  d <- sim_probit(100, seed = 6)
  xt <- matrix(runif(6), 3, 2)
  grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2), range = c(0.2, 0.4)))
  fit <- function(cov_params)
    pred_prob(d$y, d$locs, xt, "matern15", cov_params, m = 20,
              n_samples = 4000, reorder = "none")$prob

  set.seed(11)
  one <- pred_prob_est_gp(d$y, d$locs, xt, "matern15", grid, m = 20,
                          n_samples = 4000, reorder = "none")

  # The search takes two uniform random numbers for its seed and the prediction
  # takes the next two, so a separate prediction gives the same result after two are
  # skipped.
  set.seed(11)
  runif(2)
  expect_equal(as.numeric(one$prob), as.numeric(fit(one$best)), tolerance = 1e-12)

  set.seed(11)
  expect_gt(max(abs(as.numeric(one$prob) - as.numeric(fit(one$best)))), 1e-8)
})

test_that("the integrated search returns plain vectors", {
  d <- sim_probit(60, seed = 5)
  grid <- rbind(c(1, 0.2), c(2, 0.3))
  for (n_test in c(1L, 3L)) {
    xt <- matrix(runif(2 * n_test), n_test, 2)
    res <- pred_prob_est_gp(d$y, d$locs, xt, "matern15", grid, m = 10,
                            n_samples = 600)
    expect_null(dim(res$prob))
    expect_null(dim(res$rel_err))
    expect_length(res$prob, n_test)
    expect_length(res$rel_err, n_test)
    expect_null(dim(res$log_lik))
    expect_length(res$log_lik, nrow(grid))
  }
})

test_that("estimate_gp_params() leaves the caller's random numbers unaffected by seed", {
  d    <- sim_probit(30)
  grid <- rbind(c(1, 0.2), c(1, 0.4))
  fit  <- function(seed) {
    estimate_gp_params(d$y, d$locs, "matern15", grid, m = 5L, n_samples = 600L,
                       seed = seed)
  }
  set.seed(1)
  expected <- runif(3)
  set.seed(1)
  a <- fit(3)
  expect_identical(runif(3), expected)
  set.seed(2)
  b <- fit(3)
  expect_identical(a, b)

  set.seed(1)
  expect_false(identical(fit(NULL)$log_lik, fit(NULL)$log_lik))

  # A session in which the random number generator has not been used.
  rm(".Random.seed", envir = globalenv())
  fit(3)
  expect_false(exists(".Random.seed", envir = globalenv(), inherits = FALSE))
})
