# The orderings, and the search for the conditioning sets with and without a stored
# covariance matrix.

test_that("the kernel and dense paths agree at every reorder setting", {
  d <- sim_probit(110, seed = 2)
  xt <- matrix(runif(6), 3, 2)
  s2 <- 1.3
  Omega <- build_omega(d$locs, "matern15", c(s2, 0.3))
  oc <- build_omega_cross(d$locs, xt, "matern15", c(s2, 0.3))
  onew <- rep(s2, 3)
  zero_n <- rep(0, length(d$y))
  zero_t <- rep(0, 3)

  # Equal values mean that both ways of supplying the covariance chose the same
  # ordering and conditioning sets.
  for (code in c(0L, 1L, 2L)) {
    set.seed(9)
    rk <- VeccProbit:::probit_predict_kernel(
      d$locs, as.integer(d$y), "matern15", 0.3, s2, oc, onew, zero_n, zero_t,
      m_nn = 40L, tilt = TRUE, n_samples = 20000L, reorder = code, n_threads = 1L)
    set.seed(9)
    rd <- VeccProbit:::probit_predict(
      as.integer(d$y), Omega, oc, onew, zero_n, zero_t, m_nn = 40L, tilt = TRUE,
      n_samples = 20000L, reorder = code, n_threads = 1L)
    expect_identical(rk$prob, rd$prob)
  }
})

test_that("the kd-tree neighbor search matches the brute-force scan", {
  # The anisotropic kernels scale the coordinates in different ways. With a very
  # small range, many correlations underflow to 0 and are tied.
  d <- sim_probit(150, seed = 3)
  xt <- matrix(runif(4), 2, 2)
  zn <- rep(0, length(d$y)); zt <- rep(0, 2)

  cases <- list(
    list(nm = "sqexp_aniso",        cp = c(1, 2.0, 5.0)),
    list(nm = "matern_anisotropic", cp = c(1, 0.3, 0.1, 1.5)),
    list(nm = "sqexp",              cp = c(1, 5e-4)),   # tied correlations
    list(nm = "matern15",           cp = c(1, 5e-4)))   # tied correlations
  for (cs in cases) {
    Omega <- build_omega(d$locs, cs$nm, cs$cp)
    oc <- build_omega_cross(d$locs, xt, cs$nm, cs$cp)
    onew <- rep(cs$cp[1], 2); al <- cs$cp[-1]
    for (code in c(0L, 1L, 2L, 3L)) {
      set.seed(9)
      rk <- VeccProbit:::probit_predict_kernel(
        d$locs, as.integer(d$y), cs$nm, al, cs$cp[1], oc, onew, zn, zt,
        m_nn = 30L, tilt = TRUE, n_samples = 15000L, reorder = code, n_threads = 1L)
      set.seed(9)
      rd <- VeccProbit:::probit_predict(
        as.integer(d$y), Omega, oc, onew, zn, zt, m_nn = 30L, tilt = TRUE,
        n_samples = 15000L, reorder = code, n_threads = 1L)
      expect_identical(rk$prob, rd$prob)
    }
  }
})

test_that("every reordering is exact when m >= n - 1", {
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

  # With the full conditioning sets, every ordering is exact.
  for (code in c(0L, 1L, 2L, 3L)) {
    set.seed(7)
    r <- VeccProbit:::vecc_pmvn(a, b, Sig, m_nn = n - 1L, tilt = TRUE,
                                n_samples = 30000L, reorder = code)
    expect_lt(abs(r$log_prob - truth), 0.01)
  }
})

test_that("the grid search runs and predicts under every reorder setting", {
  d <- sim_probit(200, seed = 6)
  xt <- matrix(runif(4), 2, 2)
  grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2), range = c(0.2, 0.4)))

  for (ro in c("none", "fic", "vecchia")) {
    set.seed(5)
    r <- pred_prob_est_gp(d$y, d$locs, xt, "matern15", grid, m = 30,
                          n_samples = 6000, reorder = ro)
    expect_length(r$log_lik, nrow(grid))
    expect_true(all(is.finite(r$log_lik)))
    expect_true(r$best_index >= 1 && r$best_index <= nrow(grid))
    expect_true(all(r$prob > 0 & r$prob < 1))
  }
})

test_that("reordering does not depend on the thread count", {
  d <- sim_probit(120, seed = 4)
  xt <- matrix(runif(8), 4, 2)
  set.seed(3); p1 <- pred_prob(d$y, d$locs, xt, "matern15", c(1, 0.3), m = 30,
                               n_samples = 12000, n_threads = 1, reorder = "fic")
  set.seed(3); p2 <- pred_prob(d$y, d$locs, xt, "matern15", c(1, 0.3), m = 30,
                               n_samples = 12000, n_threads = 2, reorder = "fic")
  expect_identical(p1$prob, p2$prob)
})
