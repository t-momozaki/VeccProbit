// R-callable entry points.

// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

#include "vecc/cdf.h"
#include "vecc/reorder.h"
#include "vecc/vecchia.h"
#include "vecc/oracle.h"
#include "probit/ratio.h"
#include "probit/kernel_cov.h"
#include "kernels.h"

using namespace veccprobit;

namespace {

vecc::ReorderMethod as_reorder(int code) {
  switch (code) {
    case 1:  return vecc::ReorderMethod::FIC;
    case 2:  return vecc::ReorderMethod::VECCHIA;
    case 3:  return vecc::ReorderMethod::UNIVAR;
    default: return vecc::ReorderMethod::NONE;
  }
}

}  // namespace

//' Vecchia approximation of a multivariate normal probability
//'
//' Estimates \eqn{\log P(a < X < b)} for \eqn{X \sim N(0, \Sigma)} using the
//' Vecchia approximation of Cao and Katzfuss (2025).
//'
//' @param a,b Integration limits; may contain \code{-Inf} and \code{Inf}.
//' @param Sigma_r Covariance matrix.
//' @param m_nn Conditioning set size. The approximation is exact once
//'   \code{m_nn >= nrow(Sigma_r) - 1}.
//' @param tilt Use minimax exponential tilting (VMET). \code{FALSE} gives the
//'   untilted separation-of-variables estimator (VSOV).
//' @param n_samples Number of quasi-Monte-Carlo points.
//' @param reorder Variable ordering: 0 none, 1 fully independent conditional,
//'   2 Vecchia, 3 univariate.
//' @return A list with \code{log_prob}, \code{rel_err} and \code{ok}.
//' @keywords internal
// [[Rcpp::export]]
Rcpp::List vecc_pmvn(const arma::vec& a, const arma::vec& b,
                     const Rcpp::NumericMatrix& Sigma_r, int m_nn, bool tilt,
                     int n_samples, int reorder) {
  // Refers to the R matrix without copying it.
  const arma::mat Sigma(const_cast<double*>(Sigma_r.begin()),
                        Sigma_r.nrow(), Sigma_r.ncol(),
                        /*copy_aux_mem=*/false, /*strict=*/true);
  const met::CdfResult r =
      vecc::cdf(a, b, Sigma, m_nn, tilt, n_samples, as_reorder(reorder));

  return Rcpp::List::create(Rcpp::Named("log_prob") = r.log_prob,
                            Rcpp::Named("rel_err")  = r.rel_err,
                            Rcpp::Named("ok")       = r.ok);
}

//' Probit-GP predictive probabilities
//'
//' Computes \eqn{P(y_{new} = 1 \mid y)} at one or more test locations using the
//' ratio estimator of Cao, Durante and Genton (2022) under the Vecchia
//' approximation. The numerator and the denominator use the same Monte Carlo
//' samples, which reduces the Monte Carlo error of the ratio.
//'
//' @param y Binary responses (0/1), length n.
//' @param Omega_r GP covariance of the training locations (\eqn{n \times n},
//'   including the marginal variance).
//' @param Omega_cross Cross-covariance, \eqn{n \times n_{test}}, with
//'   \code{Omega_cross[i, t] = K(x_i, x_new_t)}.
//' @param omega_new Prior variances \code{K(x_new_t, x_new_t)}, length n_test.
//' @param mean GP prior mean at the training locations, length n. Enters only
//'   through the integration limits \eqn{b = D \xi}.
//' @param mean_new GP prior mean at the test locations, length n_test.
//' @param m_nn Vecchia conditioning-set size.
//' @param tilt Use minimax exponential tilting (VMET) rather than plain
//'   separation of variables (VSOV).
//' @param n_samples Number of quasi-Monte-Carlo points.
//' @param reorder Variable ordering: 0 none, 1 fully independent conditional,
//'   2 Vecchia, 3 univariate.
//' @param n_threads Number of OpenMP threads for the Monte Carlo sampling. The
//'   result does not depend on the number of threads.
//' @return A list with \code{prob}, \code{log_numer}, \code{log_denom},
//'   \code{rel_err}, \code{ok} and \code{tilt_failed}. \code{prob} is \code{NA}
//'   where it could not be computed. \code{tilt_failed} is \code{TRUE} if tilting
//'   was requested but its solver did not converge, so that VSOV was used.
//' @keywords internal
// [[Rcpp::export]]
Rcpp::List probit_predict(const arma::ivec& y,
                          const Rcpp::NumericMatrix& Omega_r,
                          const arma::mat& Omega_cross,
                          const arma::vec& omega_new, const arma::vec& mean,
                          const arma::vec& mean_new, int m_nn, bool tilt,
                          int n_samples, int reorder, int n_threads) {
  // Refers to the R matrix without copying it.
  const arma::mat Omega(const_cast<double*>(Omega_r.begin()),
                        Omega_r.nrow(), Omega_r.ncol(),
                        /*copy_aux_mem=*/false, /*strict=*/true);
  const probit::RatioResult r = probit::predict(
      y, Omega, Omega_cross, omega_new, mean, mean_new, m_nn, tilt, n_samples,
      as_reorder(reorder), n_threads);

  return Rcpp::List::create(Rcpp::Named("prob")      = r.prob,
                            Rcpp::Named("log_numer")  = r.log_numer,
                            Rcpp::Named("log_denom")  = r.log_denom,
                            Rcpp::Named("rel_err")    = r.rel_err,
                            Rcpp::Named("ok")         = r.ok,
                            Rcpp::Named("tilt_failed") = r.tilt_failed);
}

//' Probit-GP predictive probabilities from a named kernel
//'
//' As [probit_predict()], but the training covariance is evaluated from the
//' locations and the kernel on demand.
//'
//' @param locs Training locations, \eqn{n \times d}.
//' @param y Binary responses (0/1), length n.
//' @param cov_name Kernel name (see [build_omega()]).
//' @param alpha Correlation parameters (the kernel parameters after the
//'   marginal variance).
//' @param sigma2 GP marginal variance.
//' @param Omega_cross,omega_new Cross-covariances to the test points and their
//'   prior variances, as in [probit_predict()].
//' @param mean,mean_new,m_nn,tilt,n_samples,reorder,n_threads As in
//'   [probit_predict()].
//' @return As [probit_predict()].
//' @keywords internal
// [[Rcpp::export]]
Rcpp::List probit_predict_kernel(const arma::mat& locs, const arma::ivec& y,
                                 std::string cov_name, const arma::vec& alpha,
                                 double sigma2, const arma::mat& Omega_cross,
                                 const arma::vec& omega_new,
                                 const arma::vec& mean, const arma::vec& mean_new,
                                 int m_nn, bool tilt, int n_samples,
                                 int reorder, int n_threads) {
  const int kernel_type = kernel_name_to_type(cov_name.c_str());
  const probit::RatioResult r = probit::predict_kernel(
      locs, y, kernel_type, alpha, sigma2, Omega_cross, omega_new, mean,
      mean_new, m_nn, tilt, n_samples, as_reorder(reorder), n_threads);

  return Rcpp::List::create(Rcpp::Named("prob")      = r.prob,
                            Rcpp::Named("log_numer")  = r.log_numer,
                            Rcpp::Named("log_denom")  = r.log_denom,
                            Rcpp::Named("rel_err")    = r.rel_err,
                            Rcpp::Named("ok")         = r.ok,
                            Rcpp::Named("tilt_failed") = r.tilt_failed);
}

//' Probit-GP log marginal likelihood from a named kernel
//'
//' Evaluates \eqn{\log \Phi_n(D \xi;\, I + D \Omega D)} with the covariance taken
//' from the kernel on demand.
//'
//' @param locs,y,cov_name,alpha,sigma2,mean As in [probit_predict_kernel()].
//' @param m_nn,tilt,n_samples,reorder,n_threads As in [probit_predict()].
//' @return A list with \code{log_lik}, which is \code{-Inf} if it could not be
//'   computed, and \code{tilt_failed}, as in [probit_predict()].
//' @keywords internal
// [[Rcpp::export]]
Rcpp::List probit_loglik_kernel(const arma::mat& locs, const arma::ivec& y,
                                std::string cov_name, const arma::vec& alpha,
                                double sigma2, const arma::vec& mean, int m_nn,
                                bool tilt, int n_samples, int reorder,
                                int n_threads) {
  const int kernel_type = kernel_name_to_type(cov_name.c_str());
  const probit::LoglikResult r = probit::loglik_kernel(
      locs, y, kernel_type, alpha, sigma2, mean, m_nn, tilt, n_samples,
      as_reorder(reorder), n_threads);
  return Rcpp::List::create(Rcpp::Named("log_lik")     = r.log_lik,
                            Rcpp::Named("tilt_failed") = r.tilt_failed);
}

//' Logarithm of a sum of exponentials
//'
//' @param v Numeric vector; may contain \code{-Inf}.
//' @return \eqn{\log \sum_i \exp(v_i)}.
//' @keywords internal
// [[Rcpp::export]]
double log_sum_exp(const arma::vec& v) { return probit::log_sum_exp(v); }

//' Grid search and prediction in one pass
//'
//' All grid rows use the same quasi-Monte Carlo points, ordering and
//' conditioning sets, chosen at the first row. The prediction uses new points.
//'
//' @param locs,y,cov_name,mean,mean_new As in [probit_predict_kernel()].
//' @param x_new Test locations, \eqn{n_{test} \times d}.
//' @param cov_params_grid One candidate per row, each \code{c(sigma2, alpha...)}.
//' @param m_nn,tilt,n_samples,reorder,n_threads As in [probit_predict()].
//' @return A list with \code{prob}, \code{rel_err}, \code{log_numer},
//'   \code{log_denom}, \code{log_lik} (one per grid row), \code{best_index}
//'   (1-based; 0 if no row could be evaluated), \code{ok} and
//'   \code{n_tilt_failed}, the number of grid rows at which VSOV was used because
//'   the solver for the tilting parameter did not converge.
//' @keywords internal
// [[Rcpp::export]]
Rcpp::List probit_estimate_and_predict_kernel(
    const arma::mat& locs, const arma::ivec& y, const arma::mat& x_new,
    std::string cov_name, const arma::mat& cov_params_grid,
    const arma::vec& mean, const arma::vec& mean_new, int m_nn, bool tilt,
    int n_samples, int reorder, int n_threads) {
  const int kernel_type = kernel_name_to_type(cov_name.c_str());
  const probit::GridResult g = probit::estimate_and_predict_kernel(
      locs, y, x_new, kernel_type, cov_params_grid, mean, mean_new, m_nn, tilt,
      n_samples, as_reorder(reorder), n_threads);

  return Rcpp::List::create(
      Rcpp::Named("prob")       = g.pred.prob,
      Rcpp::Named("rel_err")    = g.pred.rel_err,
      Rcpp::Named("log_numer")  = g.pred.log_numer,
      Rcpp::Named("log_denom")  = g.pred.log_denom,
      Rcpp::Named("log_lik")    = g.log_lik,
      Rcpp::Named("best_index") = g.best_index + 1,   // 1-based for R
      Rcpp::Named("ok")         = g.pred.ok,
      Rcpp::Named("n_tilt_failed") = g.n_tilt_failed);
}
