# VeccProbit 0.1.0

First release.

* `pred_prob()` computes predictive probabilities for probit Gaussian process
  models.
* `log_marginal_likelihood()` evaluates the marginal likelihood, and
  `estimate_gp_params()` selects the hyperparameters over a grid.
* `pred_prob_est_gp()` selects the hyperparameters and predicts in one call.
* `build_omega()` and `build_omega_cross()` build the covariance and the
  cross-covariance for the supported kernels.
