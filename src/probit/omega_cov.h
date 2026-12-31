#ifndef VECCPROBIT_PROBIT_OMEGA_COV_H
#define VECCPROBIT_PROBIT_OMEGA_COV_H

// Accessor (vecc/oracle.h) for Sigma = I + D Omega D with a stored Omega:
//
//   Sigma(i, i) = 1 + Omega(i, i)
//   Sigma(i, j) = (2 y_i - 1)(2 y_j - 1) Omega(i, j),   i != j
//
// It refers to Omega and to the signs 2 y_i - 1, which must exist as long as
// the accessor.

#include <RcppArmadillo.h>

namespace veccprobit {
namespace probit {

class OmegaCov {
 public:
  // ysign has the entries 2 y_i - 1. Omega is the covariance of the Gaussian
  // process.
  OmegaCov(const arma::vec& ysign, const arma::mat& Omega)
      : Omega_(Omega), ysign_(ysign.memptr()),
        n_(static_cast<int>(Omega.n_rows)) {}

  arma::uword n() const { return static_cast<arma::uword>(n_); }

  double diag(arma::uword i) const { return Omega_(i, i) + 1.0; }

  double at(arma::uword i, arma::uword j) const {
    if (i == j) return diag(i);
    // If Omega is sigma2 times the correlation matrix, the values are the same
    // as those of KernelCov.
    return ysign_[i] * ysign_[j] * Omega_(i, j);
  }

  arma::mat block(const arma::uvec& idx) const {
    const arma::uword k = idx.n_elem;
    arma::mat B(k, k);
    for (arma::uword b = 0; b < k; ++b) {
      B(b, b) = diag(idx(b));
      for (arma::uword a = b + 1; a < k; ++a) {
        const double v = at(idx(a), idx(b));
        B(a, b) = v;
        B(b, a) = v;
      }
    }
    return B;
  }

 private:
  const arma::mat& Omega_;
  const double*    ysign_;
  int              n_;
};

}  // namespace probit
}  // namespace veccprobit

#endif  // VECCPROBIT_PROBIT_OMEGA_COV_H
