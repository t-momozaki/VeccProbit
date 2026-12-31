# Functions shared by the tests. The data are generated from the probit model, y_i ~
# Bernoulli(Phi(f_i)) with f a Gaussian process.
sim_probit <- function(n, cov_name = "matern15", cov_params = c(1, 0.3),
                       d = 2, seed = 1) {
  set.seed(seed)
  locs <- matrix(runif(n * d), n, d)
  K <- build_omega(locs, cov_name, cov_params)
  f <- as.numeric(t(chol(K + diag(1e-8, n))) %*% rnorm(n))
  y <- as.integer(runif(n) < pnorm(f))
  list(locs = locs, y = y, f = f, cov_name = cov_name, cov_params = cov_params)
}

# The predictive probability without the Vecchia approximation, by TruncatedNormal.
# For small n.
exact_pred <- function(y, locs, x_new, cov_name, cov_params, B = 1e5) {
  n <- length(y)
  D <- 2 * y - 1
  Omega <- build_omega(locs, cov_name, cov_params)
  s2 <- cov_params[1]
  # TruncatedNormal uses isSymmetric(), which also compares the row and column
  # names.
  sym <- function(A) { A <- (A + t(A)) / 2; dimnames(A) <- NULL; A }
  Sig <- sym(diag(n) + outer(D, D) * Omega)
  ld <- log(as.numeric(TruncatedNormal::pmvnorm(
    rep(0, n), Sig, lb = rep(-Inf, n), ub = rep(0, n), B = B)))
  oc <- as.numeric(build_omega_cross(locs, matrix(x_new, 1), cov_name, cov_params))
  Om <- rbind(cbind(Omega, oc), c(oc, s2))
  Ds <- c(D, 1)
  Ss <- sym(diag(n + 1) + outer(Ds, Ds) * Om)
  ln <- log(as.numeric(TruncatedNormal::pmvnorm(
    rep(0, n + 1), Ss, lb = rep(-Inf, n + 1), ub = rep(0, n + 1), B = B)))
  exp(ln - ld)
}

# The Vecchia factorization of src/vecc/vecchia.h in R, because the package does not
# return it.
vecchia_factor_R <- function(Sigma, m) {
  d <- nrow(Sigma)
  sdv <- sqrt(diag(Sigma))
  A <- matrix(0, d, d); l <- numeric(d)
  for (i in seq_len(d)) {
    if (i == 1L) { l[1] <- sdv[1]; next }
    j <- seq_len(i - 1L)
    strength <- abs(Sigma[i, j]) / (sdv[i] * sdv[j])
    k <- min(m, i - 1L)
    ord <- order(strength, -j, decreasing = TRUE)      # ties go to the smaller index
    ci <- sort(j[ord[seq_len(k)]])
    cbar <- c(i, ci)
    u <- solve(Sigma[cbar, cbar], c(1, numeric(length(ci))))
    l[i] <- 1 / sqrt(u[1])
    A[i, ci] <- -u[-1] / u[1]
  }
  list(A = A, l = l)
}

# The covariance matrix implied by the approximation, (I - A)^{-1} diag(l^2) (I -
# A)^{-T}.
sigma_from_factor <- function(f) {
  d <- length(f$l)
  G <- solve(diag(d) - f$A) %*% diag(f$l)
  S <- tcrossprod(G)
  S <- (S + t(S)) / 2
  dimnames(S) <- NULL
  S
}

# The log density of N(0, Sigma) at each row.
log_dmvn <- function(X, Sigma) {
  R <- chol(Sigma)
  Z <- backsolve(R, t(X), transpose = TRUE)
  -0.5 * ncol(X) * log(2 * pi) - sum(log(diag(R))) - 0.5 * colSums(Z^2)
}
