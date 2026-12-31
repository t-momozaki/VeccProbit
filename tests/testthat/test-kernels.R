# The kernels at two locations whose distance is 5. With range 5 the scaled distance
# is 1, so the correlations are known constants.
P <- rbind(c(0, 0), c(3, 4))

off <- function(cov_name, cov_params) {
  build_omega(P, cov_name, cov_params)[1, 2]
}

test_that("fixed-smoothness isotropic kernels take their closed-form values", {
  expect_equal(off("matern05", c(1, 5)), exp(-1), tolerance = 1e-12)
  expect_equal(off("exponential", c(1, 5)), exp(-1), tolerance = 1e-12)
  expect_equal(off("matern15", c(1, 5)), 2 * exp(-1), tolerance = 1e-12)
  expect_equal(off("matern25", c(1, 5)), (7 / 3) * exp(-1), tolerance = 1e-12)
  expect_equal(off("sqexp", c(1, 5)), exp(-0.5), tolerance = 1e-12)
})

test_that("'exponential' is exactly Matern 1/2", {
  expect_identical(build_omega(P, "exponential", c(1, 5)),
                   build_omega(P, "matern05", c(1, 5)))
})

test_that("the marginal variance scales the whole covariance", {
  expect_equal(build_omega(P, "matern15", c(2, 5)),
               2 * build_omega(P, "matern15", c(1, 5)), tolerance = 1e-12)
  expect_equal(diag(build_omega(P, "matern25", c(1.5, 5))), c(1.5, 1.5),
               tolerance = 1e-12)
})

test_that("the anisotropic squared exponential weights each coordinate", {
  # The exponent is (1/9)(9) + (1/16)(16) = 2.
  expect_equal(off("sqexp_aniso", c(1, 1 / 3, 1 / 4)), exp(-2), tolerance = 1e-12)
})

test_that("the anisotropic Matern reduces to a weighted distance", {
  # The scaled distance is sqrt(9/9 + 16/16) = sqrt(2).
  expect_equal(off("matern_anisotropic", c(1, 3, 4, 1.5)),
               (1 + sqrt(2)) * exp(-sqrt(2)), tolerance = 1e-12)
})

test_that("the general isotropic Matern matches its fixed-nu special case", {
  expect_identical(build_omega(P, "matern_isotropic", c(1, 5, 1.5)),
                   build_omega(P, "matern15", c(1, 5)))
})

test_that("the general Matern matches the Bessel-function definition", {
  bessel_matern <- function(z, nu) {
    2^(1 - nu) / gamma(nu) * z^nu * besselK(z, nu)
  }
  expect_equal(off("matern_isotropic", c(1, 5, 0.75)),
               bessel_matern(1, 0.75), tolerance = 1e-10)
  expect_equal(off("matern_anisotropic", c(1, 3, 4, 0.75)),
               bessel_matern(sqrt(2), 0.75), tolerance = 1e-10)
})

test_that("the cross-covariance uses the same closed form", {
  train <- matrix(c(0, 0), 1, 2)
  test  <- matrix(c(3, 4), 1, 2)
  cross <- build_omega_cross(train, test, "matern15", c(1, 5))
  expect_equal(dim(cross), c(1L, 1L))
  expect_equal(cross[1, 1], 2 * exp(-1), tolerance = 1e-12)
})

test_that("the general Matern is correct where the Bessel function overflows", {
  # Reference values computed with 40 significant digits.
  at <- function(z, nu) {
    build_omega(rbind(0, z), "matern_isotropic", c(1, 1, nu))[1, 2]
  }
  expect_identical(at(1e-100, 3.7), 1)
  expect_equal(at(1e-4, 50), 0.9999999999489796, tolerance = 1e-14)
  expect_equal(at(1e-3, 80), 0.999999996835443, tolerance = 1e-14)
  expect_equal(at(0.01, 100), 0.9999997474747797, tolerance = 1e-14)
  expect_equal(at(0.05, 100), 0.999993686888818, tolerance = 1e-14)

  aniso <- build_omega(rbind(c(0, 0), c(1e-100, 0)), "matern_anisotropic",
                       c(1, 0.3, 0.3, 3.7))
  expect_identical(aniso[1, 2], 1)
})

test_that("nearly coincident locations work with a general smoothness", {
  d <- sim_probit(40)
  d$locs[1, ] <- 0
  xt <- rbind(c(1e-100, 0), c(0, 0))
  p <- lapply(1:2, function(t) {
    set.seed(3)
    pred_prob(d$y, d$locs, xt[t, ], "matern_isotropic", c(1, 0.3, 3.7), m = 10,
              n_samples = 600)
  })
  expect_identical(p[[1]], p[[2]])
})

test_that("a smoothness above 100 is rejected", {
  locs <- matrix(runif(20), 10, 2)
  expect_error(build_omega(locs, "matern_isotropic", c(1, 0.3, 101)),
               "smoothness must be at most 100")
  expect_error(build_omega(locs, "matern_anisotropic", c(1, 0.3, 0.3, 101)),
               "smoothness must be at most 100")
  expect_true(all(is.finite(build_omega(locs, "matern_isotropic",
                                        c(1, 0.3, 100)))))
})
