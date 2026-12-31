// The integrand of integrand.h.

#include "integrand.h"
#include "../met/numerics.h"

#include <cmath>
#include <limits>
#include <vector>

namespace veccprobit {
namespace vecc {

double integrand(const double* w, const VecchiaFactor& f,
                 const arma::vec& gamma, const arma::vec& a,
                 const arma::vec& b, double* x_out) {
  const arma::uword d = f.l.n_elem;
  static const double NEG_INF = -std::numeric_limits<double>::infinity();

  // Allocate only if the caller gives no buffer. x needs no initial values
  // because A is strictly lower triangular.
  std::vector<double> xbuf;
  double* x = x_out;
  if (x == nullptr) {
    xbuf.resize(d);
    x = xbuf.data();
  }

  double log_h = 0.0;

  for (arma::uword i = 0; i < d; ++i) {
    double mu = 0.0;
    for (arma::uword k = f.Aptr[i]; k < f.Aptr[i + 1]; ++k) {
      mu += f.Aval[k] * x[f.Acol[k]];
    }

    const double li = f.l(i);
    const double gi = gamma(i);
    const double at = (a(i) - mu) / li - gi;
    const double bt = (b(i) - mu) / li - gi;

    // Keep w_i strictly inside (0, 1). The quasi-Monte Carlo points can be
    // exactly 0 or 1 (lattice.h). At 0 with at = -Inf, y would be -Inf while
    // log_p is finite, and the sample would be counted as h = 0 without a
    // warning.
    const double EPS = 1e-15;
    double wi = w[i];
    if (!(wi > EPS))       wi = EPS;
    if (!(wi < 1.0 - EPS)) wi = 1.0 - EPS;

    double log_p = 0.0;
    const double y_raw = met::norminvp1_w(wi, at, bt, log_p);

    if (!std::isfinite(log_p)) return NEG_INF;

    const double y = y_raw + gi;
    x[i] = mu + y * li;

    log_h += log_p - gi * y + 0.5 * gi * gi;
  }

  if (!std::isfinite(log_h)) return NEG_INF;
  return log_h;
}

}  // namespace vecc
}  // namespace veccprobit
