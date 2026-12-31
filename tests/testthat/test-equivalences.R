# Computations that must give the same values.

test_that("the kernel and dense paths are identical given the same seed", {
  d <- sim_probit(110, seed = 2)
  xt <- matrix(runif(6), 3, 2)
  s2 <- 1.3
  Omega <- build_omega(d$locs, "matern15", c(s2, 0.3))
  oc <- build_omega_cross(d$locs, xt, "matern15", c(s2, 0.3))
  onew <- rep(s2, 3)

  zero_n <- rep(0, length(d$y))
  zero_t <- rep(0, 3)

  set.seed(9)
  rk <- VeccProbit:::probit_predict_kernel(
    d$locs, as.integer(d$y), "matern15", 0.3, s2, oc, onew, zero_n, zero_t,
    m_nn = 40L, tilt = TRUE, n_samples = 20000L, reorder = 0L, n_threads = 1L)
  set.seed(9)
  rd <- VeccProbit:::probit_predict(
    as.integer(d$y), Omega, oc, onew, zero_n, zero_t, m_nn = 40L, tilt = TRUE,
    n_samples = 20000L, reorder = 0L, n_threads = 1L)

  expect_identical(rk$prob, rd$prob)
})

test_that("the result does not depend on the thread count", {
  d <- sim_probit(120, seed = 4)
  xt <- matrix(runif(8), 4, 2)
  set.seed(3); p1 <- pred_prob(d$y, d$locs, xt, "matern15", c(1, 0.3), m = 30,
                               n_samples = 12000, n_threads = 1)
  # CRAN allows at most two threads in checks.
  set.seed(3); p2 <- pred_prob(d$y, d$locs, xt, "matern15", c(1, 0.3), m = 30,
                               n_samples = 12000, n_threads = 2)
  expect_identical(p1$prob, p2$prob)
})

test_that("the Vecchia MVN probability is exact when m >= n - 1", {
  skip_on_cran()
  skip_if_not_installed("TruncatedNormal")
  set.seed(1)
  n <- 25
  locs <- as.matrix(expand.grid(seq(0, 1, length.out = 5),
                                seq(0, 1, length.out = 5)))
  Sig <- build_omega(locs, "matern15", c(0.05, 0.3))
  diag(Sig) <- diag(Sig) + 1
  a <- rep(-Inf, n); b <- rep(0, n)
  truth <- log(as.numeric(TruncatedNormal::pmvnorm(
    rep(0, n), Sig, lb = a, ub = b, B = 2e5)))
  set.seed(7)
  r <- VeccProbit:::vecc_pmvn(a, b, Sig, m_nn = n - 1L, tilt = TRUE,
                              n_samples = 30000L, reorder = 0L)
  # The approximation is exact, so only Monte Carlo error remains.
  expect_lt(abs(r$log_prob - truth), 0.01)
})
