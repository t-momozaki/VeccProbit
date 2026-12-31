# reorder = "random" and "sumcoord" must give the same values as sorting the rows of
# y, locs and mean by hand and using "none".

order_fixture <- function(n = 80) {
  d <- sim_probit(n, seed = 21)
  d$mean  <- 0.6 * d$locs[, 1] - 0.4
  d$x_new <- matrix(runif(8), 4, 2)
  d$mean_new <- 0.6 * d$x_new[, 1] - 0.4
  # With an anisotropic kernel, the conditioning sets differ between the rows of the
  # grid.
  d$grid <- rbind(c(1, 1, 4), c(1, 4, 1), c(3, 2, 2))
  d
}

take <- function(d, o) {
  d$y <- d$y[o]; d$locs <- d$locs[o, , drop = FALSE]; d$mean <- d$mean[o]
  d
}

predict_at <- function(d, ...) {
  pred_prob(d$y, d$locs, d$x_new, "matern15", c(1, 0.3), m = 10, n_samples = 3000,
            mean = d$mean, mean_new = d$mean_new, ...)
}

loglik_at <- function(d, cov_params, ...) {
  log_marginal_likelihood(d$y, d$locs, "sqexp_aniso", cov_params, m = 10,
                          n_samples = 3000, mean = d$mean, ...)
}

search_grid <- function(d, ...) {
  estimate_gp_params(d$y, d$locs, "sqexp_aniso", d$grid, m = 10, n_samples = 3000,
                     mean = d$mean, ...)
}

search_and_predict <- function(d, ...) {
  pred_prob_est_gp(d$y, d$locs, d$x_new, "sqexp_aniso", d$grid, m = 10,
                   n_samples = 3000, mean = d$mean, mean_new = d$mean_new, ...)
}

# ---- "sumcoord" -------------------------------------------------------------

test_that("sumcoord equals sorting by the coordinate sum and asking for none", {
  d      <- order_fixture()
  sorted <- take(d, order(d$locs[, 1] + d$locs[, 2]))

  for (method in c("VMET", "VSOV")) {
    set.seed(5); got  <- predict_at(d, method = method, reorder = "sumcoord")
    set.seed(5); want <- predict_at(sorted, method = method, reorder = "none")
    expect_identical(got, want)
  }

  set.seed(5); got  <- loglik_at(d, d$grid[1, ], reorder = "sumcoord")
  set.seed(5); want <- loglik_at(sorted, d$grid[1, ], reorder = "none")
  expect_identical(got, want)

  expect_identical(search_grid(d, reorder = "sumcoord", seed = 5L),
                   search_grid(sorted, reorder = "none", seed = 5L))

  set.seed(5); got  <- search_and_predict(d, reorder = "sumcoord")
  set.seed(5); want <- search_and_predict(sorted, reorder = "none")
  expect_identical(got, want)
})

test_that("sumcoord does not depend on the order of the input rows", {
  d <- order_fixture()
  shuffled <- take(d, rev(seq_along(d$y)))
  set.seed(5); p1 <- predict_at(d, reorder = "sumcoord")
  set.seed(5); p2 <- predict_at(shuffled, reorder = "sumcoord")
  expect_identical(p1, p2)
})

# ---- "random", the default --------------------------------------------------

test_that("the default is one random order of the training rows, drawn first", {
  d <- order_fixture()
  n <- length(d$y)

  # Two seeds give two different orderings.
  for (s in c(5, 6)) {
    set.seed(s); got <- predict_at(d)
    set.seed(s); o <- sample.int(n)
    want <- predict_at(take(d, o), reorder = "none")
    expect_identical(got, want)
  }

  set.seed(5); got <- loglik_at(d, d$grid[1, ])
  set.seed(5); o <- sample.int(n)
  want <- loglik_at(take(d, o), d$grid[1, ], reorder = "none")
  expect_identical(got, want)

  set.seed(5); got <- search_and_predict(d)
  set.seed(5); o <- sample.int(n)
  want <- search_and_predict(take(d, o), reorder = "none")
  expect_identical(got, want)
})

test_that("the default is the setting named random", {
  d <- order_fixture()
  set.seed(5); p_default <- predict_at(d)
  set.seed(5); p_random  <- predict_at(d, reorder = "random")
  expect_identical(p_default, p_random)
})

test_that("set.seed reproduces the result under the default", {
  d <- order_fixture()
  for (f in list(predict_at, search_grid, search_and_predict)) {
    set.seed(8); r1 <- f(d)
    set.seed(8); r2 <- f(d)
    expect_identical(r1, r2)
  }
})

test_that("every grid point of estimate_gp_params is scored in the same random order", {
  d <- order_fixture()
  n <- length(d$y)
  fit <- search_grid(d, seed = 5L)

  set.seed(5); o <- sample.int(n)
  by_hand <- vapply(seq_len(nrow(d$grid)), function(g) {
    set.seed(5); sample.int(n)
    loglik_at(take(d, o), d$grid[g, ], reorder = "none")
  }, numeric(1))
  expect_identical(fit$log_lik, by_hand)
  expect_identical(fit$best_index, which.max(by_hand))
})

test_that("both grid searches agree under one seed when the kernel is isotropic", {
  d <- order_fixture()
  grid <- as.matrix(expand.grid(sigma2 = c(0.5, 1, 2), range = c(0.2, 0.4)))
  for (ro in c("random", "sumcoord", "none")) {
    fit <- estimate_gp_params(d$y, d$locs, "matern15", grid, m = 10, n_samples = 3000,
                              reorder = ro, seed = 5L)
    set.seed(5)
    one <- pred_prob_est_gp(d$y, d$locs, d$x_new, "matern15", grid, m = 10,
                            n_samples = 3000, reorder = ro)
    expect_identical(as.numeric(one$log_lik), fit$log_lik)
  }
})

test_that("the test location comes last in the random order", {
  # The reference value is computed in R from the Vecchia approximation with the
  # test location last. At m = 3 the value changes with the ordering, so other
  # orderings are checked to give different values.
  skip_on_cran()
  skip_if_not_installed("TruncatedNormal")
  n <- 20L; m <- 3L; cov_params <- c(9, 0.5)
  d     <- sim_probit(n, "matern15", cov_params, seed = 30)
  x_new <- matrix(c(0.45, 0.55), 1, 2)

  set.seed(6)
  o <- sample.int(n)

  log_prob <- function(Sigma) {
    log(as.numeric(TruncatedNormal::pmvnorm(
      rep(0, nrow(Sigma)), Sigma, lb = rep(-Inf, nrow(Sigma)), ub = rep(0, nrow(Sigma)),
      B = 1e5)))
  }
  # place: the position of the test location among the n + 1 locations.
  vecchia_ratio <- function(o, place) {
    s     <- append(2 * d$y[o] - 1, 1, after = place - 1L)
    locs  <- d$locs[o, ]
    locs  <- rbind(locs[seq_len(place - 1L), ], x_new,
                   locs[seq_len(n)[seq_len(n) >= place], ])
    Sigma <- diag(n + 1L) + outer(s, s) * build_omega(locs, "matern15", cov_params)
    Sig_V <- sigma_from_factor(vecchia_factor_R(Sigma, m))
    exp(log_prob(Sig_V) - log_prob(Sig_V[-place, -place]))
  }

  set.seed(6)
  got <- pred_prob(d$y, d$locs, x_new, "matern15", cov_params, m = m,
                   n_samples = 2e5)$prob
  expect_lt(abs(got - vecchia_ratio(o, n + 1L)), 4e-3)
  expect_gt(abs(got - vecchia_ratio(o, 1L)), 1e-2)
  expect_gt(abs(got - vecchia_ratio(seq_len(n), n + 1L)), 1e-2)
})
