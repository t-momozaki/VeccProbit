# With the test location placed last, the factor of the denominator is the leading
# block of the factor of the numerator, so the two can be computed together.
# vecchia_factor_R() is in helper-data.R.

# The covariance matrices of the denominator and the numerator.
shared_factor_covariances <- function(n, cov_name, cov_params, seed = 1L) {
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

test_that("the numerator's Vecchia factors share the denominator's leading block", {
  n <- 60L
  for (cov_name in c("matern15", "sqexp")) {
    cv <- shared_factor_covariances(n, cov_name, c(1, 0.3))
    for (m in c(15L, 30L)) {
      fa <- vecchia_factor_R(cv$Sigma, m)
      fb <- vecchia_factor_R(cv$Sigma_aug, m)
      info <- sprintf("%s, m = %d", cov_name, m)
      expect_lt(max(abs(fb$A[seq_len(n), seq_len(n)] - fa$A)), 1e-10)
      expect_lt(max(abs(fb$l[seq_len(n)] - fa$l)), 1e-10)
    }
  }
})
