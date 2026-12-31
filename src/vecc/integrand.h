#ifndef VECCPROBIT_VECC_INTEGRAND_H
#define VECCPROBIT_VECC_INTEGRAND_H

// The integrand of the VMET estimator, Algorithm 1 of Cao and Katzfuss (2025):
//
//   x = 0, h = 1
//   for i = 1, ..., d:
//       mu_i = A(i, .) x
//       at_i = (a_i - mu_i) / l_i - gamma_i
//       bt_i = (b_i - mu_i) / l_i - gamma_i
//       p_i  = Phi(bt_i) - Phi(at_i)
//       y_i  = Phi^{-1}(w_i p_i + Phi(at_i)) + gamma_i
//       x_i  = mu_i + l_i y_i
//       h    = h p_i phi(y_i) / phi(y_i - gamma_i)
//
// The product is computed on the log scale, where the last factor is -gamma_i
// y_i + gamma_i^2 / 2. With gamma = 0 this is the VSOV integrand.

#include <RcppArmadillo.h>
#include "vecchia.h"

namespace veccprobit {
namespace vecc {

// Returns log h at the point w in (0, 1)^d, or -Inf if some p_i is 0. If x_out
// is not null, it receives x, which the predictive probability needs.
double integrand(const double* w, const VecchiaFactor& f,
                 const arma::vec& gamma, const arma::vec& a,
                 const arma::vec& b, double* x_out = nullptr);

}  // namespace vecc
}  // namespace veccprobit

#endif  // VECCPROBIT_VECC_INTEGRAND_H
