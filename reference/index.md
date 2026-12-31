# Package index

## Prediction

Predictive probabilities for a probit Gaussian process model, computed
as a ratio of multivariate normal probabilities under the Vecchia
approximation.

- [`pred_prob()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob.md)
  : Predictive probabilities for a probit Gaussian process model
- [`pred_prob_est_gp()`](https://t-momozaki.github.io/VeccProbit/reference/pred_prob_est_gp.md)
  : Estimate hyperparameters and predict in one call

## Hyperparameters

Evaluating the marginal likelihood and maximizing it over a grid.

- [`log_marginal_likelihood()`](https://t-momozaki.github.io/VeccProbit/reference/log_marginal_likelihood.md)
  : Log marginal likelihood of a probit Gaussian process model
- [`estimate_gp_params()`](https://t-momozaki.github.io/VeccProbit/reference/estimate_gp_params.md)
  : Estimate Gaussian process hyperparameters by grid search

## Covariance

Building the covariance and cross-covariance for the supported kernels.

- [`build_omega()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
  [`build_omega_cross()`](https://t-momozaki.github.io/VeccProbit/reference/build_omega.md)
  : Gaussian process covariance and cross-covariance
