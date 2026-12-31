#ifndef VECCPROBIT_PROBIT_RATIO_H
#define VECCPROBIT_PROBIT_RATIO_H

// Predictive probabilities for a probit Gaussian process model as a ratio of
// two multivariate normal probabilities (Cao, Durante and Genton, 2022,
// Proposition 1),
//
//   P(y_{n+1} = 1 | y) = Phi_{n+1}(D* xi*; I + D* Omega* D*)
//                        / Phi_n(D xi; I + D Omega D),
//
// with D = diag(2 y_i - 1), and Omega and xi the prior covariance and mean. An
// asterisk denotes the same quantity with the test location added. Both
// probabilities are evaluated with the Vecchia approximation of Cao and
// Katzfuss (2025).
//
// The test location is placed last and its tilting parameter is 0. The
// integrand of the numerator is then
//   h(x_1, ..., x_n) p(x_1, ..., x_n),
// where x_1, ..., x_n are the variables of the denominator, h is its integrand
// (vecc/integrand.h), and p is the conditional probability of y_{n+1} = 1
// given x_1, ..., x_n. Both are averaged over the same Monte Carlo samples
// (Cao et al., 2022, Eq. 7), so the estimate is a weighted average of values
// of p and lies between 0 and 1.
//
// The ordering is chosen from the training locations only. It must not be
// chosen again with a test location added: the numerator and the denominator
// would then come from different approximations, and their ratio would not be
// a conditional probability.

#include <RcppArmadillo.h>
#include "../vecc/reorder.h"

namespace veccprobit {
namespace probit {

struct RatioResult {
  arma::vec prob;        // predictive probability; NA if not computed
  arma::vec log_numer;   // log of the numerator
  double    log_denom;   // log of the denominator, the log marginal likelihood
  arma::vec rel_err;     // relative standard error of prob; NA if not computed
  bool      ok;          // false if the training covariance was not factorized
  bool      tilt_failed; // the tilting solver did not converge, so VSOV was used
};

struct LoglikResult {
  double log_lik;        // -Inf if it could not be computed
  bool   tilt_failed;    // as in RatioResult
};

struct GridResult {
  RatioResult pred;          // predictions at the selected hyperparameters
  arma::vec   log_lik;       // log marginal likelihood at each row of the grid
  int         best_index;    // row of the maximum, from 0; -1 if none was computed
  int         n_tilt_failed; // number of rows at which VSOV was used instead
};

// log(sum(exp(v))).
double log_sum_exp(const arma::vec& v);

// Predictive probabilities at n_test locations.
//
//   y            n responses, 0 or 1
//   Omega        n x n prior covariance at the training locations
//   Omega_cross  n x n_test covariances between training and test locations
//   omega_new    n_test prior variances at the test locations
//   mean         n prior means; mean_new, those at the test locations
//   m_nn         conditioning-set size
//   tilt         true for VMET, false for VSOV
//   n_samples    number of quasi-Monte Carlo points
//   reorder      ordering of the training locations
//   n_threads    number of threads; at most 12 are used
//
// The prior mean enters only through the limits: b_i = (2 y_i - 1) mean_i.
RatioResult predict(const arma::ivec& y, const arma::mat& Omega,
                    const arma::mat& Omega_cross, const arma::vec& omega_new,
                    const arma::vec& mean, const arma::vec& mean_new,
                    int m_nn, bool tilt, int n_samples,
                    vecc::ReorderMethod reorder, int n_threads);

// The same with Omega computed from the locations when needed. alpha contains
// the correlation parameters (kernels.h).
RatioResult predict_kernel(const arma::mat& locs, const arma::ivec& y,
                           int kernel_type, const arma::vec& alpha,
                           double sigma2, const arma::mat& Omega_cross,
                           const arma::vec& omega_new, const arma::vec& mean,
                           const arma::vec& mean_new, int m_nn, bool tilt,
                           int n_samples, vecc::ReorderMethod reorder,
                           int n_threads);

// The log marginal likelihood.
LoglikResult loglik_kernel(const arma::mat& locs, const arma::ivec& y,
                           int kernel_type, const arma::vec& alpha,
                           double sigma2, const arma::vec& mean, int m_nn,
                           bool tilt, int n_samples,
                           vecc::ReorderMethod reorder, int n_threads);

// Grid search followed by prediction at the best row. Each row of
// cov_params_grid is c(sigma2, alpha).
//
// All rows use the same quasi-Monte Carlo points, ordering and conditioning
// sets. The ordering and the conditioning sets are chosen at the first row.
// The prediction uses new points and the factor computed in the search.
GridResult estimate_and_predict_kernel(
    const arma::mat& locs, const arma::ivec& y, const arma::mat& x_new,
    int kernel_type, const arma::mat& cov_params_grid, const arma::vec& mean,
    const arma::vec& mean_new, int m_nn, bool tilt, int n_samples,
    vecc::ReorderMethod reorder, int n_threads);

}  // namespace probit
}  // namespace veccprobit

#endif  // VECCPROBIT_PROBIT_RATIO_H
