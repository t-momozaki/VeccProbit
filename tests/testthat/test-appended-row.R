# The row that the test location adds to the Vecchia factorization:
#
#   (i)   the density with the test location is the density without it times the
#         conditional density given by the added row;
#   (ii)  the added row is the conditional distribution under Sigma*_V, the covariance
#         matrix implied by the approximation of Sigma*;
#   (iii) at m = n - 1 the denominator is exact but the numerator is not;
#   (iv)  at m = n both are exact.

appended_row_covariances <- function(n, cov_name, cov_params = c(1, 0.3), seed = 3L) {
  s <- sim_probit(n, cov_name, cov_params, seed = seed)
  D <- 2 * s$y - 1
  Omega <- build_omega(s$locs, cov_name, cov_params)
  x_new <- matrix(runif(2), 1, 2)
  oc <- as.numeric(build_omega_cross(s$locs, x_new, cov_name, cov_params))
  Om <- rbind(cbind(Omega, oc), c(oc, cov_params[1]))
  Ds <- c(D, 1)                                        # the test location is last
  list(Sigma     = diag(n) + outer(D, D) * Omega,
       Sigma_aug = diag(n + 1) + outer(Ds, Ds) * Om)
}

test_that("(i) the augmented Vecchia density factorizes through the appended row", {
  n <- 8L
  set.seed(11L)
  # Points near the mode and points far in the tails.
  X <- rbind(matrix(rnorm(40 * (n + 1)), 40, n + 1),
             -abs(matrix(rnorm(10 * (n + 1)), 10, n + 1)) * 6)
  for (cov_name in c("matern15", "sqexp")) {
    cv <- appended_row_covariances(n, cov_name)
    for (m in c(3L, 5L)) {
      f  <- vecchia_factor_R(cv$Sigma, m)              # denominator factor
      fa <- vecchia_factor_R(cv$Sigma_aug, m)          # numerator factor
      lhs <- log_dmvn(X, sigma_from_factor(fa))
      # The density without the test location uses the factor of the denominator.
      Xn  <- X[, seq_len(n), drop = FALSE]
      rhs <- log_dmvn(Xn, sigma_from_factor(f)) +
        dnorm(X[, n + 1L], mean = as.numeric(Xn %*% fa$A[n + 1L, seq_len(n)]),
              sd = fa$l[n + 1L], log = TRUE)
      expect_lt(max(abs(lhs - rhs)), 1e-9)
    }
  }
})

test_that("(ii) the appended row is the conditional law under Sigma*_V", {
  n <- 8L
  set.seed(12L)
  X <- matrix(rnorm(25 * n), 25, n)
  for (cov_name in c("matern15", "sqexp")) {
    cv <- appended_row_covariances(n, cov_name)
    for (m in c(3L, 5L)) {
      fa <- vecchia_factor_R(cv$Sigma_aug, m)
      Sv <- sigma_from_factor(fa)
      # The conditional distribution computed from Sigma*_V.
      cross <- Sv[seq_len(n), n + 1L]
      R <- chol(Sv[seq_len(n), seq_len(n)])
      g <- backsolve(R, backsolve(R, cross, transpose = TRUE))
      sd_direct <- sqrt(Sv[n + 1L, n + 1L] - sum(cross * g))
      expect_lt(max(abs(as.numeric(X %*% g) -
                        as.numeric(X %*% fa$A[n + 1L, seq_len(n)]))), 1e-9)
      expect_lt(abs(sd_direct - fa$l[n + 1L]), 1e-9)
    }
  }
})

test_that("(iii) at m = n-1 the denominator is exact but the numerator is not", {
  n <- 8L
  for (cov_name in c("matern15", "sqexp")) {
    cv <- appended_row_covariances(n, cov_name)
    # The last training location has n - 1 locations before it.
    f <- vecchia_factor_R(cv$Sigma, n - 1L)
    expect_lt(max(abs(sigma_from_factor(f) - cv$Sigma)), 1e-10)
    # The test location has n locations before it, one of which is left out.
    fa <- vecchia_factor_R(cv$Sigma_aug, n - 1L)
    expect_gt(max(abs(sigma_from_factor(fa) - cv$Sigma_aug)), 1e-6)
  }
})

test_that("(iv) at m = n both factorizations are exact", {
  n <- 8L
  for (cov_name in c("matern15", "sqexp")) {
    cv <- appended_row_covariances(n, cov_name)
    fa <- vecchia_factor_R(cv$Sigma_aug, n)
    expect_lt(max(abs(sigma_from_factor(fa) - cv$Sigma_aug)), 1e-10)
  }
})

test_that("pred_prob reproduces the exact ratio at m = n", {
  skip_on_cran()
  skip_if_not_installed("TruncatedNormal")
  n <- 8L
  cov_params <- c(1, 0.3)
  for (cov_name in c("matern15", "sqexp")) {
    s <- sim_probit(n, cov_name, cov_params, seed = 3L)
    x_new <- matrix(runif(2), 1, 2)
    truth <- exact_pred(s$y, s$locs, x_new, cov_name, cov_params, B = 2e5)
    set.seed(7L)
    got <- pred_prob(s$y, s$locs, x_new, cov_name, cov_params,
                     m = n, method = "VMET", n_samples = 2e5L)$prob
    expect_lt(abs(got - truth), 5e-3)
  }
})
