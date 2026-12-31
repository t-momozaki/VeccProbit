// The estimators of ratio.h.

#include "ratio.h"
#include "kernel_cov.h"
#include "omega_cov.h"

#include "../vecc/vecchia.h"
#include "../vecc/oracle.h"
#include "../vecc/tilting.h"
#include "../vecc/integrand.h"
#include "../met/numerics.h"
#include "../met/lattice.h"

#include <Rmath.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace veccprobit {
namespace probit {

namespace {

const double NEG_INF = -std::numeric_limits<double>::infinity();

// Number of independent randomizations of the points, called batches below.
const int NB = 12;

// The conditional distribution of the test location given its conditioning
// set.
struct AugmentedRow {
  arma::uvec c;      // conditioning set
  arma::vec  coeff;  // coefficients of the conditional mean
  double     l;      // conditional standard deviation
  double     b_new;  // upper limit, the prior mean
  bool       ok;
};

// Condition the test location on the m_nn training locations with the largest
// |rho|. sigma_cross is in the order of S. The checks are those of
// vecchia_factor() in vecchia.h.
template <class Cov>
AugmentedRow augment_row(const Cov& S, const arma::vec& sigma_cross,
                         double sigma_new, int m_nn) {
  const arma::uword n = S.n();
  const arma::uword m = std::min<arma::uword>(m_nn, n);

  AugmentedRow r;
  r.ok = true;

  arma::vec score(n);
  for (arma::uword i = 0; i < n; ++i)
    score(i) = std::abs(sigma_cross(i)) / std::sqrt(S.diag(i));

  std::vector<arma::uword> idx(n);
  for (arma::uword i = 0; i < n; ++i) idx[i] = i;
  std::nth_element(idx.begin(), idx.begin() + m, idx.end(),
                   [&](arma::uword a, arma::uword b) {
                     if (score(a) != score(b)) return score(a) > score(b);
                     return a < b;
                   });
  idx.resize(m);
  std::sort(idx.begin(), idx.end());
  r.c = arma::uvec(idx.data(), m);

  const arma::mat Scc = S.block(r.c);
  const arma::vec scc = sigma_cross.elem(r.c);

  arma::mat R;
  if (!arma::chol(R, Scc)) { r.ok = false; return r; }

  const double dmin = R.diag().min();
  const double dmax = R.diag().max();
  if (!std::isfinite(dmin) || dmin <= 1e-7 * dmax) { r.ok = false; return r; }

  arma::vec tmp;
  if (!arma::solve(tmp, arma::trimatl(R.t()), scc) ||
      !arma::solve(r.coeff, arma::trimatu(R), tmp)) {
    r.ok = false;
    return r;
  }

  const double var = sigma_new - arma::dot(scc, r.coeff);
  if (!std::isfinite(var) || var <= 0.0) { r.ok = false; return r; }
  r.l = std::sqrt(var);
  return r;
}

// Add exp(v) to the sum acc * exp(m).
inline void lse_add(double& m, double& acc, double v) {
  if (v == NEG_INF) return;
  if (v > m) {
    acc = acc * std::exp(m - v) + 1.0;
    m   = v;
  } else {
    acc += std::exp(v - m);
  }
}

// The result when no probability could be computed: NA, because 0 is a
// possible estimate.
RatioResult all_missing(arma::uword n_test, bool ok) {
  RatioResult r;
  r.prob        = arma::vec(n_test, arma::fill::value(NA_REAL));
  r.log_numer   = arma::vec(n_test, arma::fill::value(NA_REAL));
  r.log_denom   = NEG_INF;
  r.rel_err     = arma::vec(n_test, arma::fill::value(NA_REAL));
  r.ok          = ok;
  r.tilt_failed = false;
  return r;
}

// Whether VSOV was used because the tilting solver did not converge.
bool tilt_failed(const vecc::VeccTilting& s, bool tilt) {
  return tilt && s.converged && s.f.ok && !s.tilted;
}

// Averages the integrands of the denominator and of the numerator for each
// test location over the same points. The points of a batch depend only on the
// seed and the batch number, and each batch writes only its own elements, so
// the result does not depend on the number of threads.
RatioResult run_estimator(const vecc::VeccTilting& s,
                          const std::vector<AugmentedRow>& aug, int n_samples,
                          int n_threads, uint64_t seed) {
  const arma::uword n      = s.f.l.n_elem;
  const arma::uword n_test = aug.size();

  // Points per batch: at least n_samples in total, and even for fill_batch().
  if (n_samples < NB) n_samples = NB;
  int Bb = (n_samples + NB - 1) / NB;
  if (Bb & 1) ++Bb;

  met::LatticeQmc gen(static_cast<unsigned>(n));
  if (!gen.ok()) return all_missing(n_test, false);

  if (n_threads < 1) n_threads = 1;
  if (n_threads > NB) n_threads = NB;

  arma::vec ld_bar(NB);                         // log denominator of each batch
  arma::mat ln_bar(n_test, NB);                 // log numerators of each batch

  // The loop must not call R, which is not thread-safe.
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
  for (int bt = 0; bt < NB; ++bt) {
    std::vector<double> X(static_cast<std::size_t>(n) * Bb);
    arma::vec xw(n);
    gen.fill_batch(X.data(), static_cast<unsigned>(Bb), seed,
                   static_cast<unsigned>(bt));

    double md = NEG_INF, accd = 0.0;
    arma::vec mn(n_test, arma::fill::value(NEG_INF));
    arma::vec accn(n_test, arma::fill::zeros);

    for (int k = 0; k < Bb; ++k) {
      const double log_h = vecc::integrand(&X[static_cast<std::size_t>(k) * n],
                                           s.f, s.gamma, s.a, s.b, xw.memptr());
      if (!std::isfinite(log_h)) continue;

      lse_add(md, accd, log_h);

      for (arma::uword t = 0; t < n_test; ++t) {
        if (!aug[t].ok) continue;
        double mu = 0.0;
        for (arma::uword j = 0; j < aug[t].c.n_elem; ++j)
          mu += aug[t].coeff(j) * xw(aug[t].c(j));
        const double log_p = met::lnNpr(NEG_INF, (aug[t].b_new - mu) / aug[t].l);
        lse_add(mn(t), accn(t), log_h + log_p);
      }
    }

    ld_bar(bt) = (md == NEG_INF) ? NEG_INF
                                 : md + std::log(accd) - std::log((double)Bb);
    for (arma::uword t = 0; t < n_test; ++t)
      ln_bar(t, bt) = (mn(t) == NEG_INF)
                          ? NEG_INF
                          : mn(t) + std::log(accn(t)) - std::log((double)Bb);
  }

  // The estimate is the ratio of the overall averages, and the standard error
  // comes from the ratios of the batches.
  RatioResult r;
  r.prob      = arma::vec(n_test);
  r.log_numer = arma::vec(n_test);
  r.rel_err   = arma::vec(n_test);
  r.ok          = true;
  r.tilt_failed = false;

  const double Md = ld_bar.max();
  r.log_denom =
      std::isfinite(Md) ? Md + std::log(arma::mean(arma::exp(ld_bar - Md)))
                        : NEG_INF;
  const double log_denom = r.log_denom;

  for (arma::uword t = 0; t < n_test; ++t) {
    if (!aug[t].ok || !std::isfinite(log_denom)) {
      r.prob(t) = r.log_numer(t) = r.rel_err(t) = NA_REAL;
      continue;
    }

    const arma::rowvec ln = ln_bar.row(t);
    const double Mn = ln.max();
    const double log_numer =
        std::isfinite(Mn) ? Mn + std::log(arma::mean(arma::exp(ln - Mn)))
                          : NEG_INF;

    r.log_numer(t) = log_numer;
    r.prob(t) = std::exp(log_numer - log_denom);

    const arma::rowvec Pb = arma::exp(ln - ld_bar.t());
    const double meanP = arma::mean(Pb);
    // The error is NA if a batch has no valid sample or the probability
    // underflows to 0, because 0 would mean that there is no error.
    const bool has_spread = Pb.is_finite() && meanP > 0.0 && r.prob(t) > 0.0;
    r.rel_err(t) = has_spread
                       ? arma::stddev(Pb) / std::sqrt((double)NB) / meanP
                       : NA_REAL;
  }

  return r;
}

// The covariances of the test location t with the training locations,
// multiplied by the signs 2 y_i - 1 and in the order given by perm.
arma::vec permuted_cross(const arma::ivec& y, const arma::mat& Omega_cross,
                         const arma::uvec& perm, arma::uword t) {
  const arma::uword n = perm.n_elem;
  arma::vec sc(n);
  for (arma::uword k = 0; k < n; ++k) {
    const arma::uword o = perm(k);
    sc(k) = (2.0 * y(o) - 1.0) * Omega_cross(o, t);
  }
  return sc;
}

// The upper limits (2 y_i - 1) mean_i.
arma::vec limits_from_mean(const arma::ivec& y, const arma::vec& mean) {
  const arma::uword n = mean.n_elem;
  arma::vec b(n);
  for (arma::uword i = 0; i < n; ++i) b(i) = (2.0 * y(i) - 1.0) * mean(i);
  return b;
}

// A seed from R's random number generator, which must not be called in
// parallel.
uint64_t draw_seed() {
  const double u0 = R::unif_rand();
  const double u1 = R::unif_rand();
  return met::make_base_seed(u0, u1);
}

// The accessor refers to locs, ysign and alpha, which must exist as long as
// the accessor.
KernelCov make_kernel_cov(const arma::mat& locs, const arma::vec& ysign,
                          int kernel_type, const arma::vec& alpha,
                          double sigma2) {
  return KernelCov(locs.memptr(), ysign.memptr(),
                   static_cast<int>(locs.n_rows),
                   static_cast<int>(locs.n_cols), alpha.memptr(),
                   static_cast<int>(alpha.n_elem), kernel_type, sigma2);
}

arma::vec label_signs(const arma::ivec& y) {
  arma::vec s(y.n_elem);
  for (arma::uword i = 0; i < y.n_elem; ++i) s(i) = 2.0 * y(i) - 1.0;
  return s;
}

// predict() and predict_kernel() for a covariance accessor S (vecc/oracle.h).
template <class Cov>
RatioResult predict_impl(const Cov& S, const arma::ivec& y,
                         const arma::mat& Omega_cross,
                         const arma::vec& omega_new, const arma::vec& mean,
                         const arma::vec& mean_new, int m_nn, bool tilt,
                         int n_samples, vecc::ReorderMethod reorder,
                         int n_threads) {
  const arma::uword n      = S.n();
  const arma::uword n_test = Omega_cross.n_cols;
  if (n == 0 || n_test == 0) return all_missing(n_test, true);

  const arma::vec a(n, arma::fill::value(NEG_INF));
  const arma::vec b = limits_from_mean(y, mean);

  const vecc::VeccTilting s =
      vecc::prepare_reordered(S, a, b, m_nn, tilt, reorder);
  if (!s.converged || !s.f.ok) return all_missing(n_test, false);

  // Sp holds s.perm by reference.
  const vecc::PermutedCov<Cov> Sp(S, s.perm);
  std::vector<AugmentedRow> aug(n_test);
  for (arma::uword t = 0; t < n_test; ++t) {
    aug[t] = augment_row(Sp, permuted_cross(y, Omega_cross, s.perm, t),
                         1.0 + omega_new(t), m_nn);
    aug[t].b_new = mean_new(t);
  }

  RatioResult r = run_estimator(s, aug, n_samples, n_threads, draw_seed());
  r.tilt_failed = tilt_failed(s, tilt);
  return r;
}

}  // anonymous namespace

double log_sum_exp(const arma::vec& v) {
  double m = NEG_INF, acc = 0.0;
  for (arma::uword i = 0; i < v.n_elem; ++i) lse_add(m, acc, v(i));
  return (m == NEG_INF) ? NEG_INF : m + std::log(acc);
}

RatioResult predict(const arma::ivec& y, const arma::mat& Omega,
                    const arma::mat& Omega_cross, const arma::vec& omega_new,
                    const arma::vec& mean, const arma::vec& mean_new,
                    int m_nn, bool tilt, int n_samples,
                    vecc::ReorderMethod reorder, int n_threads) {
  const arma::vec ysign = label_signs(y);
  const OmegaCov  S(ysign, Omega);
  return predict_impl(S, y, Omega_cross, omega_new, mean, mean_new, m_nn, tilt,
                      n_samples, reorder, n_threads);
}

RatioResult predict_kernel(const arma::mat& locs, const arma::ivec& y,
                           int kernel_type, const arma::vec& alpha,
                           double sigma2, const arma::mat& Omega_cross,
                           const arma::vec& omega_new, const arma::vec& mean,
                           const arma::vec& mean_new, int m_nn, bool tilt,
                           int n_samples, vecc::ReorderMethod reorder,
                           int n_threads) {
  const arma::vec ysign = label_signs(y);
  const KernelCov S = make_kernel_cov(locs, ysign, kernel_type, alpha, sigma2);
  return predict_impl(S, y, Omega_cross, omega_new, mean, mean_new, m_nn, tilt,
                      n_samples, reorder, n_threads);
}

LoglikResult loglik_kernel(const arma::mat& locs, const arma::ivec& y,
                           int kernel_type, const arma::vec& alpha,
                           double sigma2, const arma::vec& mean, int m_nn,
                           bool tilt, int n_samples,
                           vecc::ReorderMethod reorder, int n_threads) {
  const arma::uword n = locs.n_rows;
  if (n == 0) return {0.0, false};

  const arma::vec ysign = label_signs(y);
  const KernelCov S = make_kernel_cov(locs, ysign, kernel_type, alpha, sigma2);

  const arma::vec a(n, arma::fill::value(NEG_INF));
  const arma::vec b = limits_from_mean(y, mean);

  const vecc::VeccTilting s =
      vecc::prepare_reordered(S, a, b, m_nn, tilt, reorder);
  if (!s.converged || !s.f.ok) return {NEG_INF, false};

  // Without test locations, only the denominator is computed.
  const RatioResult r =
      run_estimator(s, std::vector<AugmentedRow>(), n_samples, n_threads,
                    draw_seed());
  return {r.ok ? r.log_denom : NEG_INF, tilt_failed(s, tilt)};
}

GridResult estimate_and_predict_kernel(
    const arma::mat& locs, const arma::ivec& y, const arma::mat& x_new,
    int kernel_type, const arma::mat& cov_params_grid, const arma::vec& mean,
    const arma::vec& mean_new, int m_nn, bool tilt, int n_samples,
    vecc::ReorderMethod reorder, int n_threads) {
  const arma::uword n      = locs.n_rows;
  const arma::uword n_test = x_new.n_rows;
  const arma::uword K      = cov_params_grid.n_rows;
  const arma::uword d      = locs.n_cols;

  GridResult out;
  out.log_lik.set_size(K);
  out.best_index    = -1;
  out.n_tilt_failed = 0;

  const arma::vec ysign = label_signs(y);
  const arma::vec a(n, arma::fill::value(NEG_INF));
  const arma::vec b = limits_from_mean(y, mean);

  // The same points at every row.
  const uint64_t seed = draw_seed();

  vecc::VeccTilting best_s;
  arma::vec         best_alpha;
  double            best_sigma2 = 0.0;
  double            best_ll     = NEG_INF;
  bool              have_best   = false;

  // Filled at the first row and used at the others.
  vecc::VeccStructure st;

  for (arma::uword k = 0; k < K; ++k) {
    const double    sigma2_k = cov_params_grid(k, 0);
    const arma::vec alpha_k  =
        cov_params_grid.row(k).cols(1, cov_params_grid.n_cols - 1).t();

    const KernelCov S =
        make_kernel_cov(locs, ysign, kernel_type, alpha_k, sigma2_k);
    vecc::VeccTilting s =
        vecc::prepare_cached(S, a, b, m_nn, tilt, reorder, &st);

    if (!s.converged || !s.f.ok) { out.log_lik(k) = NEG_INF; continue; }
    if (tilt_failed(s, tilt)) ++out.n_tilt_failed;

    const RatioResult r = run_estimator(s, std::vector<AugmentedRow>(),
                                        n_samples, n_threads, seed);
    out.log_lik(k) = r.ok ? r.log_denom : NEG_INF;

    if (out.log_lik(k) > best_ll) {
      best_ll     = out.log_lik(k);
      out.best_index = static_cast<int>(k);
      best_s      = std::move(s);
      best_alpha  = alpha_k;
      best_sigma2 = sigma2_k;
      have_best   = true;
    }
  }

  if (!have_best || n_test == 0) {
    out.pred = all_missing(n_test, have_best);
    return out;
  }

  // Predict at the best row with its factor and tilting parameter.
  const KernelCov S =
      make_kernel_cov(locs, ysign, kernel_type, best_alpha, best_sigma2);

  arma::mat Omega_cross(n, n_test);
  compute_omega_cross(locs.memptr(), static_cast<int>(n), x_new.memptr(),
                      static_cast<int>(n_test), static_cast<int>(d),
                      best_alpha.memptr(), static_cast<int>(best_alpha.n_elem),
                      kernel_type, Omega_cross.memptr());
  Omega_cross *= best_sigma2;

  const vecc::PermutedCov<KernelCov> Sp(S, st.perm);
  std::vector<AugmentedRow> aug(n_test);
  for (arma::uword t = 0; t < n_test; ++t) {
    aug[t] = augment_row(Sp, permuted_cross(y, Omega_cross, st.perm, t),
                         1.0 + best_sigma2, m_nn);
    aug[t].b_new = mean_new(t);
  }

  // New points, because the row was selected with the points of the search.
  out.pred = run_estimator(best_s, aug, n_samples, n_threads, draw_seed());
  return out;
}

}  // namespace probit
}  // namespace veccprobit
