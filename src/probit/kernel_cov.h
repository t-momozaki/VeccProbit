#ifndef VECCPROBIT_PROBIT_KERNEL_COV_H
#define VECCPROBIT_PROBIT_KERNEL_COV_H

// Accessor (vecc/oracle.h) for Sigma = I + D Omega D, computed from the
// locations when an entry is needed:
//
//   Sigma(i, i) = 1 + sigma2
//   Sigma(i, j) = (2 y_i - 1)(2 y_j - 1) sigma2 corr(x_i, x_j),   i != j
//
// It stores pointers to the locations, the signs 2 y_i - 1 and alpha, which
// must exist as long as the accessor.

#include <RcppArmadillo.h>
#include "../kernels.h"

namespace veccprobit {
namespace probit {

class KernelCov {
 public:
  // locs is n x d and stored by column. ysign has the entries 2 y_i - 1.
  KernelCov(const double* locs, const double* ysign, int n, int d,
            const double* alpha, int alpha_len, int kernel_type, double sigma2)
      : locs_(locs), ysign_(ysign), n_(n), d_(d), alpha_(alpha),
        alpha_len_(alpha_len), kernel_type_(kernel_type), sigma2_(sigma2),
        diag_(1.0 + sigma2) {}

  arma::uword n() const { return static_cast<arma::uword>(n_); }

  double diag(arma::uword) const { return diag_; }

  double at(arma::uword i, arma::uword j) const {
    if (i == j) return diag_;
    const double corr = kernel_corr(locs_, static_cast<int>(i),
                                    static_cast<int>(j), n_, d_, alpha_,
                                    alpha_len_, kernel_type_);
    return ysign_[i] * ysign_[j] * sigma2_ * corr;
  }

  arma::mat block(const arma::uvec& idx) const {
    const arma::uword k = idx.n_elem;
    arma::mat B(k, k);
    for (arma::uword b = 0; b < k; ++b) {
      B(b, b) = diag_;
      for (arma::uword a = b + 1; a < k; ++a) {
        const double v = at(idx(a), idx(b));
        B(a, b) = v;
        B(b, a) = v;
      }
    }
    return B;
  }

  arma::uword dim() const { return static_cast<arma::uword>(d_); }

  // Coordinate k of location i, scaled so that |corr(i, j)| decreases with the
  // Euclidean distance. neighbor_sets() in vecc/vecchia.h uses it to find the
  // conditioning sets. In sqexp_aniso the coordinates are multiplied by
  // alpha_k; in the other kernels they are divided by the range.
  double scaled_loc(arma::uword i, arma::uword k) const {
    const double x = locs_[i + static_cast<arma::uword>(k) *
                                    static_cast<arma::uword>(n_)];
    switch (kernel_type_) {
      case KERNEL_SQEXP_ANISO:
        return x * alpha_[k];
      case KERNEL_MATERN_ANISO:
        return x / alpha_[k];
      default:
        return x / alpha_[0];
    }
  }

 private:
  const double* locs_;
  const double* ysign_;
  int           n_, d_;
  const double* alpha_;
  int           alpha_len_, kernel_type_;
  double        sigma2_;
  double        diag_;
};

}  // namespace probit
}  // namespace veccprobit

#endif  // VECCPROBIT_PROBIT_KERNEL_COV_H
