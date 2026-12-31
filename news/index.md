# Changelog

## VeccProbit 0.1.0

First release.

- [`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md)
  computes predictive probabilities for probit Gaussian process models.
- [`log_marginal_likelihood()`](https://t-momozaki.github.io/VeccProbit/reference/log_marginal_likelihood.md)
  evaluates the marginal likelihood, and
  [`estimate_gp_params()`](https://t-momozaki.github.io/VeccProbit/reference/estimate_gp_params.md)
  selects the hyperparameters over a grid.
- [`pred_prob_est_gp()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob_est_gp.md)
  selects the hyperparameters and predicts in one call.
- [`build_omega()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
  and
  [`build_omega_cross()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
  build the covariance and the cross-covariance for the supported
  kernels.
