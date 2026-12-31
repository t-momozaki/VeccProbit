# With reorder = "none", the order of the rows is the ordering, so any other
# ordering can be used by sorting the rows.

test_that("permuting the training inputs is a reordering, not a relabeling", {
  d  <- sim_probit(150, seed = 12)
  xt <- matrix(runif(8), 4, 2)
  o  <- order(rowSums(d$locs))
  run <- function(y, locs) {
    set.seed(5)
    pred_prob(y, locs, xt, d$cov_name, d$cov_params, m = 20, n_samples = 8000,
              reorder = "none")$prob
  }
  p_id  <- run(d$y, d$locs)
  p_ord <- run(d$y[o], d$locs[o, , drop = FALSE])

  # Different orderings give different approximations when m < n - 1.
  expect_false(isTRUE(all.equal(p_id, p_ord)))
  expect_true(all(p_ord > 0 & p_ord < 1))

  expect_identical(p_ord, run(d$y[o], d$locs[o, , drop = FALSE]))
})

test_that("predictions stay aligned with the rows of x_new under any input ordering", {
  d  <- sim_probit(120, seed = 13)
  xt <- matrix(runif(10), 5, 2)
  o  <- sample(length(d$y))
  set.seed(3)
  p <- pred_prob(d$y[o], d$locs[o, , drop = FALSE], xt, d$cov_name, d$cov_params,
                 m = 20, n_samples = 8000, reorder = "none")
  expect_equal(nrow(p), nrow(xt))
  set.seed(3)
  p_sub <- pred_prob(d$y[o], d$locs[o, , drop = FALSE], xt[2:3, , drop = FALSE],
                     d$cov_name, d$cov_params, m = 20, n_samples = 8000,
                     reorder = "none")
  expect_equal(p$prob[2:3], p_sub$prob, tolerance = 1e-12)
})

test_that("the responses must be permuted with the locations", {
  d  <- sim_probit(120, seed = 14)
  xt <- matrix(runif(6), 3, 2)
  o  <- order(rowSums(d$locs))
  run <- function(y, locs) {
    set.seed(9)
    pred_prob(y, locs, xt, d$cov_name, d$cov_params, m = 20, n_samples = 8000,
              reorder = "none")$prob
  }
  # Sorting locs without y assigns the responses to the wrong locations.
  expect_false(isTRUE(all.equal(run(d$y[o], d$locs[o, , drop = FALSE]),
                                run(d$y, d$locs[o, , drop = FALSE]))))
})
