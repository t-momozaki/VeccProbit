#ifndef VECCPROBIT_VECC_ORACLE_H
#define VECCPROBIT_VECC_ORACLE_H

// Covariance accessors. The computations read a covariance matrix only through
//
//   n()         the dimension
//   diag(i)     Sigma(i, i)
//   at(i, j)    Sigma(i, j)
//   block(idx)  Sigma(idx, idx)
//
// so that it can be stored (DenseCov) or computed from the locations when
// needed (probit/kernel_cov.h), which avoids storing an n x n matrix.

#include <RcppArmadillo.h>
#include <cmath>
#include <utility>

namespace veccprobit {
namespace vecc {

// A stored covariance matrix, held by reference.
class DenseCov {
 public:
  explicit DenseCov(const arma::mat& Sigma) : S_(Sigma) {}

  arma::uword n() const { return S_.n_rows; }
  double diag(arma::uword i) const { return S_(i, i); }
  double at(arma::uword i, arma::uword j) const { return S_(i, j); }
  arma::mat block(const arma::uvec& idx) const { return S_.submat(idx, idx); }

 private:
  const arma::mat& S_;
};

// The covariance S in another order: entry (i, j) is S(perm(i), perm(j)). S is
// held by value so that it can be a temporary; an accessor stores only
// references, so copying it is cheap. perm is held by reference.
template <class Cov>
class PermutedCov {
 public:
  PermutedCov(const Cov& S, const arma::uvec& perm) : S_(S), perm_(perm) {}

  arma::uword n() const { return perm_.n_elem; }
  double diag(arma::uword i) const { return S_.diag(perm_(i)); }
  double at(arma::uword i, arma::uword j) const {
    return S_.at(perm_(i), perm_(j));
  }
  arma::mat block(const arma::uvec& idx) const {
    const arma::uvec o = perm_.elem(idx);
    return S_.block(o);
  }

  // Available only if S has them. They are templates so that has_scaled_loc in
  // vecchia.h can detect whether S has them.
  template <class C = Cov>
  auto dim() const -> decltype(std::declval<const C&>().dim()) {
    return S_.dim();
  }
  template <class C = Cov>
  auto scaled_loc(arma::uword i, arma::uword k) const
      -> decltype(std::declval<const C&>().scaled_loc(i, k)) {
    return S_.scaled_loc(perm_(i), k);
  }

 private:
  Cov               S_;
  const arma::uvec& perm_;
};

// The correlation matrix of the covariance S. sd() gives the standard
// deviations. If a variance is not positive and finite, its standard deviation
// is set to 1.
//
// at() and block() divide in the same order, because the last digits of the
// correlations can decide which of two nearly tied variables is placed first.
template <class Cov>
class CorrView {
 public:
  explicit CorrView(const Cov& S) : S_(S), sd_(S.n()) {
    for (arma::uword i = 0; i < sd_.n_elem; ++i) {
      const double v = S_.diag(i);
      sd_(i) = (std::isfinite(v) && v > 0.0) ? std::sqrt(v) : 1.0;
    }
  }

  arma::uword n() const { return sd_.n_elem; }
  double diag(arma::uword i) const { return S_.diag(i) / sd_(i) / sd_(i); }
  double at(arma::uword i, arma::uword j) const {
    return S_.at(i, j) / sd_(i) / sd_(j);
  }
  arma::mat block(const arma::uvec& idx) const {
    arma::mat       B = S_.block(idx);
    const arma::vec s = sd_.elem(idx);
    B.each_col() /= s;
    B.each_row() /= s.t();
    return B;
  }

  const arma::vec& sd() const { return sd_; }

 private:
  Cov       S_;
  arma::vec sd_;
};

}  // namespace vecc
}  // namespace veccprobit

#endif  // VECCPROBIT_VECC_ORACLE_H
