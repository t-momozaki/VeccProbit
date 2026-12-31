// The estimators of cdf.h.

#include "cdf.h"
#include "integrand.h"
#include "../met/numerics.h"
#include "../met/lattice.h"

#include <Rmath.h>
#include <cmath>
#include <limits>
#include <vector>

namespace veccprobit {
namespace vecc {

namespace {

const double NEG_INF = -std::numeric_limits<double>::infinity();

// Number of independent randomizations of the points, called batches below.
const int NB = 12;

met::CdfResult degenerate(double log_prob, bool ok) {
  met::CdfResult r;
  r.log_prob = log_prob;
  r.rel_err  = 0.0;
  r.ok       = ok;
  return r;
}

}  // anonymous namespace

met::CdfResult cdf(const VeccTilting& s, int n_samples) {
  const arma::uword d = s.f.l.n_elem;

  if (d == 0) return degenerate(0.0, true);
  if (!s.converged || !s.f.ok) return degenerate(NEG_INF, false);
  if (arma::any(s.a >= s.b)) return degenerate(NEG_INF, true);

  if (d == 1) {
    const double sd = s.f.l(0);
    return degenerate(met::lnNpr(s.a(0) / sd, s.b(0) / sd), true);
  }

  // Points per batch: at least n_samples in total, and even for fill_batch().
  if (n_samples < NB) n_samples = NB;
  int Bb = (n_samples + NB - 1) / NB;
  if (Bb & 1) ++Bb;

  met::LatticeQmc gen(static_cast<unsigned>(d));
  if (!gen.ok()) return degenerate(NEG_INF, false);

  const double u0 = R::unif_rand();
  const double u1 = R::unif_rand();
  const uint64_t base_seed = met::make_base_seed(u0, u1);

  std::vector<double> X(static_cast<std::size_t>(d) * Bb);
  arma::vec log_hbar(NB);                     // log of the mean of each batch

  std::vector<double> xscratch(static_cast<std::size_t>(d));

  for (int b = 0; b < NB; ++b) {
    gen.fill_batch(X.data(), static_cast<unsigned>(Bb), base_seed,
                   static_cast<unsigned>(b));

    // The sum of the integrand values is acc * exp(m).
    double m = NEG_INF, acc = 0.0;
    for (int k = 0; k < Bb; ++k) {
      const double lh = integrand(&X[static_cast<std::size_t>(k) * d],
                                  s.f, s.gamma, s.a, s.b, xscratch.data());
      if (!std::isfinite(lh)) continue;
      if (lh > m) {
        acc = acc * std::exp(m - lh) + 1.0;
        m   = lh;
      } else {
        acc += std::exp(lh - m);
      }
    }
    log_hbar(b) = (m == NEG_INF) ? NEG_INF
                                 : (m + std::log(acc) - std::log((double)Bb));
  }

  const double M = log_hbar.max();
  if (!std::isfinite(M)) return degenerate(NEG_INF, true);

  arma::vec hb = arma::exp(log_hbar - M);
  const double mean_hb = arma::mean(hb);
  if (!(mean_hb > 0.0)) return degenerate(NEG_INF, true);

  met::CdfResult r;
  r.log_prob = M + std::log(mean_hb);
  const double sd_hb = (NB > 1) ? arma::stddev(hb) : 0.0;
  r.rel_err  = sd_hb / std::sqrt((double)NB) / mean_hb;
  r.ok       = std::isfinite(r.log_prob);
  if (!r.ok) r.log_prob = NEG_INF;
  return r;
}

met::CdfResult cdf(const arma::vec& a, const arma::vec& b,
                   const arma::mat& Sigma, int m_nn, bool tilt,
                   int n_samples, ReorderMethod reorder_method) {
  const arma::uword d = Sigma.n_rows;
  if (d == 0) return degenerate(0.0, true);
  if (arma::any(a >= b)) return degenerate(NEG_INF, true);

  return cdf(prepare_reordered(Sigma, a, b, m_nn, tilt, reorder_method),
             n_samples);
}

}  // namespace vecc
}  // namespace veccprobit
