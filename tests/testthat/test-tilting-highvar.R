# The solver for the tilting parameter must converge when the marginal variance is
# large, where its linear systems are ill-conditioned.

test_that("VMET tilts and beats VSOV at high variance and large n", {
  skip_on_cran()
  for (kernel in c("sqexp", "matern15")) {
    d  <- sim_probit(625, cov_name = kernel, cov_params = c(25, 0.1), seed = 4)
    xt <- matrix(c(0.5, 0.5), 1, 2)
    # rel_err is estimated from 12 randomizations and depends on the seed and the
    # ordering, so both are fixed.
    set.seed(7); pv <- pred_prob(d$y, d$locs, xt, kernel, c(25, 0.1),
                                 m = 30, method = "VMET", n_samples = 15000,
                                 reorder = "none")
    set.seed(7); ps <- pred_prob(d$y, d$locs, xt, kernel, c(25, 0.1),
                                 m = 30, method = "VSOV", n_samples = 15000,
                                 reorder = "none")
    # The estimates would be equal if the tilting parameter were 0.
    expect_false(identical(pv$prob, ps$prob))
    # This holds for this seed, although it need not hold for every seed.
    expect_lt(pv$rel_err, ps$rel_err)
    expect_true(pv$prob > 0 && pv$prob < 1)
  }
})

test_that("the tilted ratio matches the exact value at high variance", {
  skip_on_cran()
  skip_if_not_installed("TruncatedNormal")
  d  <- sim_probit(100, cov_name = "matern15", cov_params = c(25, 0.2), seed = 8)
  xt <- matrix(runif(4), 2, 2)
  truth <- vapply(seq_len(nrow(xt)),
                  function(t) exact_pred(d$y, d$locs, xt[t, ], "matern15",
                                         c(25, 0.2)),
                  numeric(1))
  # At m = n - 1 the approximation error is negligible compared with the Monte Carlo
  # error.
  set.seed(21)
  p <- pred_prob(d$y, d$locs, xt, "matern15", c(25, 0.2), m = length(d$y) - 1L,
                 n_samples = 40000)
  expect_lt(mean(abs(p$prob - truth)), 0.03)
})
