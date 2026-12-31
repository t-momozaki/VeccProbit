#ifndef VECCPROBIT_MET_NUMERICS_H
#define VECCPROBIT_MET_NUMERICS_H

// Functions of the standard normal distribution, Z ~ N(0, 1).
//
// lnNpr follows the three cases of Botev (2017), "The Normal Law Under Linear
// Restrictions", JRSS-B (BSD-3; see inst/COPYRIGHTS). The inverse of the
// distribution function uses the coefficients published by Acklam.

#include <RcppArmadillo.h>

namespace veccprobit {
namespace met {

constexpr double LOG_SQRT_2PI = 0.9189385332046727417803297364;  // log(sqrt(2 pi))

// log(exp(a) - exp(b)) for a >= b; NaN if a < b.
double log_diff_exp(double a, double b);

// log(exp(a) + exp(b)).
double log_sum_exp(double a, double b);

// log(Phi(b) - Phi(a)), where a and b may be infinite; -Inf if a >= b.
// Accurate in both tails.
double lnNpr(double a, double b);
arma::vec lnNpr(const arma::vec& a, const arma::vec& b);

// Moments of Z given a <= Z <= b.
struct TruncMoments {
  double w;   // log(Phi(b) - Phi(a))
  double pl;  // phi(a) / (Phi(b) - Phi(a))
  double pu;  // phi(b) / (Phi(b) - Phi(a))
  double P;   // mean
  double v;   // variance
};
TruncMoments trunc_moments(double a, double b);

// The p-quantile of Z given l <= Z <= u, that is, q with Phi(q) = Phi(l) + p
// {Phi(u) - Phi(l)}. Accurate in both tails.
double norminvp1(double p, double l, double u);
arma::vec norminvp(const arma::vec& p, const arma::vec& l, const arma::vec& u);

// norminvp1(p, l, u), also setting w = lnNpr(l, u). It evaluates the
// distribution function half as often as calling the two separately.
double norminvp1_w(double p, double l, double u, double& w);

}  // namespace met
}  // namespace veccprobit

#endif  // VECCPROBIT_MET_NUMERICS_H
