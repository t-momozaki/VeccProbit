#ifndef VECCPROBIT_VECC_REORDER_H
#define VECCPROBIT_VECC_REORDER_H

// Orderings of the variables.
//
// Implemented from Cao and Katzfuss (2025), Section 5.1 and Appendix C.
//
// FIC, VECCHIA and UNIVAR place the variables one at a time by the rule of
// Gibson, Glasbey and Elston (1994): the next variable is the one whose
// interval (a_j, b_j) has the smallest conditional probability, and it is then
// fixed at its truncated mean. They differ in the variables conditioned on:
//
//   FIC      the first m_nn variables placed.
//            O(d m_nn^4 + d log d) time.
//   VECCHIA  the m_nn placed variables most correlated with the candidate
//            (Algorithm C.2). O(d^2 m_nn^3) time.
//   UNIVAR   all placed variables (Algorithm C.1).
//            O(d^3) time and O(d^2) memory.
//   NONE     leaves the order unchanged.
//
// The times are for d variables.
//
// Correlations are compared by |rho|, not by the signed covariance as in
// Algorithm C.2 (vecchia.h).

#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "../met/numerics.h"
#include "oracle.h"

namespace veccprobit {
namespace vecc {

enum class ReorderMethod { NONE = 0, FIC = 1, VECCHIA = 2, UNIVAR = 3 };

namespace detail {

// Conditional mean and standard deviation of variable orig given that the
// variables cset equal mu_c. C is the correlation matrix, as a CorrView
// (oracle.h). Returns false if the block of C on cset is not numerically
// positive definite or the conditional variance is not positive.
template <class Cov>
bool cond_moments(const Cov& C, arma::uword orig,
                  const std::vector<arma::uword>& cset,
                  const std::vector<double>& mu_c,
                  double& mu_out, double& sd_out) {
  const arma::uword k = cset.size();
  if (k == 0) { mu_out = 0.0; sd_out = 1.0; return true; }

  arma::uvec ci(k);
  arma::vec  mc(k);
  arma::vec  cjc(k);                                 // C(orig, cset)
  for (arma::uword t = 0; t < k; ++t) {
    ci(t)  = cset[t];
    mc(t)  = mu_c[t];
    cjc(t) = C.at(orig, cset[t]);
  }

  // Cholesky factorization C(cset, cset) = L L^T, written out because the
  // blocks are small and a LAPACK call for each would take longer.
  arma::mat L = C.block(ci);
  for (arma::uword r = 0; r < k; ++r) {
    for (arma::uword c = 0; c <= r; ++c) {
      double s = L.at(r, c);
      for (arma::uword p = 0; p < c; ++p) s -= L.at(r, p) * L.at(c, p);
      if (r == c) {
        if (!(s > 0.0)) return false;
        L.at(r, c) = std::sqrt(s);
      } else {
        L.at(r, c) = s / L.at(c, c);
      }
    }
  }

  double dmin = L.at(0, 0), dmax = L.at(0, 0);
  for (arma::uword t = 1; t < k; ++t) {
    const double d = L.at(t, t);
    if (d < dmin) dmin = d;
    if (d > dmax) dmax = d;
  }
  if (!std::isfinite(dmin) || dmin <= 1e-7 * dmax) return false;

  // Solve L w1 = C(cset, orig) and L w2 = mu_c. The conditional mean is then
  // w1 . w2 and the conditional variance is 1 - ||w1||^2.
  arma::vec w1(k), w2(k);
  for (arma::uword r = 0; r < k; ++r) {
    double s1 = cjc(r), s2 = mc(r);
    for (arma::uword p = 0; p < r; ++p) {
      s1 -= L.at(r, p) * w1(p);
      s2 -= L.at(r, p) * w2(p);
    }
    const double lrr = L.at(r, r);
    w1(r) = s1 / lrr;
    w2(r) = s2 / lrr;
  }

  mu_out = arma::dot(w1, w2);
  const double var = 1.0 - arma::dot(w1, w1);
  if (!std::isfinite(var) || var <= 0.0) return false;
  sd_out = std::sqrt(var);
  return true;
}

// The univariate reordering (Algorithm C.1), as a pivoted Cholesky
// factorization of the whole covariance matrix. Unlike the other two, it takes
// the covariance and the limits without standardization.
template <class Cov>
arma::uvec univar_perm(const Cov& S, const arma::vec& a, const arma::vec& b) {
  const arma::uword d = S.n();

  arma::mat W(d, d);
  for (arma::uword j = 0; j < d; ++j)
    for (arma::uword i = 0; i < d; ++i) W.at(i, j) = S.at(i, j);

  arma::vec  Lz(d, arma::fill::zeros);       // conditional means
  arma::uvec perm = arma::regspace<arma::uvec>(0, d - 1);
  arma::vec  ap = a;
  arma::vec  bp = b;

  // Lower bound for a conditional variance. Written as !(v > eps) below so
  // that NaN is replaced as well.
  const double eps = 1e-12;

  for (arma::uword j = 0; j < d; ++j) {
    // The next variable: W(i, i) is the conditional variance of variable i
    // given the variables placed so far.
    arma::uword kbest = j;
    double      wbest = std::numeric_limits<double>::infinity();
    for (arma::uword i = j; i < d; ++i) {
      double vi = W.at(i, i);
      if (!(vi > eps)) vi = eps;
      const double s = std::sqrt(vi);
      const double w = met::lnNpr((ap(i) - Lz(i)) / s, (bp(i) - Lz(i)) / s);
      if (w < wbest) { wbest = w; kbest = i; }
    }

    if (kbest != j) {
      W.swap_rows(j, kbest);
      W.swap_cols(j, kbest);
      std::swap(Lz(j),   Lz(kbest));
      std::swap(ap(j),   ap(kbest));
      std::swap(bp(j),   bp(kbest));
      std::swap(perm(j), perm(kbest));
    }

    // Column j of the Cholesky factor, in the lower triangle of W.
    double vj = W.at(j, j);
    if (!(vj > eps)) vj = eps;
    const double Ljj = std::sqrt(vj);
    W.at(j, j) = Ljj;
    for (arma::uword i = j + 1; i < d; ++i) W.at(i, j) /= Ljj;

    // Fix the placed variable at its truncated mean and update the conditional
    // means and covariances of the rest. Both triangles are updated because
    // the swap above exchanges whole rows and columns.
    const double zj =
        met::trunc_moments((ap(j) - Lz(j)) / Ljj, (bp(j) - Lz(j)) / Ljj).P;
    for (arma::uword i = j + 1; i < d; ++i) Lz(i) += W.at(i, j) * zj;
    for (arma::uword k = j + 1; k < d; ++k) {
      const double vk = W.at(k, j);
      if (vk == 0.0) continue;
      W.at(k, k) -= vk * vk;
      for (arma::uword i = k + 1; i < d; ++i) {
        const double u = W.at(i, k) - W.at(i, j) * vk;
        W.at(i, k) = u;
        W.at(k, i) = u;
      }
    }
  }

  return perm;
}

}  // namespace detail

// The ordering as a permutation p: p(k) is the original index of the variable
// placed at position k. The conditioning sets are computed afterwards from the
// reordered covariance (vecchia.h).
//
// S is a covariance accessor (oracle.h).
template <class Cov>
arma::uvec reorder(const Cov& S, const arma::vec& a, const arma::vec& b,
                   int m_nn, ReorderMethod method) {
  const arma::uword d = S.n();
  arma::uvec perm = arma::regspace<arma::uvec>(0, d == 0 ? 0 : d - 1);
  if (d <= 1 || method == ReorderMethod::NONE) return perm;

  if (method == ReorderMethod::UNIVAR)
    return detail::univar_perm(S, a, b);

  // Algorithm C.2, line 1: standardize to unit variances.
  const CorrView<Cov> C(S);
  const arma::vec&    sd0 = C.sd();

  arma::vec as = a / sd0;
  arma::vec bs = b / sd0;

  arma::uword m = (m_nn < 1) ? 1u : static_cast<arma::uword>(m_nn);
  if (m > d - 1) m = d - 1;

  // State of the variable at each position. cset holds original indices.
  arma::vec mu(d, arma::fill::zeros);
  arma::vec sd(d, arma::fill::ones);
  std::vector<std::vector<arma::uword> > cset(d);   // conditioning set
  std::vector<std::vector<double> >      cmu(d);    // values at which it is fixed
  std::vector<std::vector<double> >      cstr(d);   // |rho| with each member
  std::vector<double>                    vmin(d);   // smallest |rho| in cstr[j]
  std::vector<arma::uword>               kmin(d);   // its position in cstr[j]

  const arma::uword phase1 =
      (method == ReorderMethod::FIC) ? std::min<arma::uword>(m, d) : d;

  for (arma::uword i = 0; i < phase1; ++i) {
    // Line 4: choose the next variable.
    arma::uword jbest = i;
    double      wbest = std::numeric_limits<double>::infinity();
    for (arma::uword j = i; j < d; ++j) {
      const arma::uword oj = perm(j);
      const double t = (as(oj) - mu(j)) / sd(j);
      const double s = (bs(oj) - mu(j)) / sd(j);
      const double w = met::lnNpr(t, s);
      if (w < wbest) { wbest = w; jbest = j; }
    }

    // Line 5: swap positions i and jbest. Every part of the state is swapped.
    if (jbest != i) {
      std::swap(perm(i), perm(jbest));
      std::swap(mu(i),   mu(jbest));
      std::swap(sd(i),   sd(jbest));
      cset[i].swap(cset[jbest]);
      cmu[i].swap(cmu[jbest]);
      cstr[i].swap(cstr[jbest]);
      std::swap(vmin[i], vmin[jbest]);
      std::swap(kmin[i], kmin[jbest]);
    }

    // Line 6: fix the placed variable at its truncated mean.
    const arma::uword oi = perm(i);
    {
      const double t = (as(oi) - mu(i)) / sd(i);
      const double s = (bs(oi) - mu(i)) / sd(i);
      mu(i) = mu(i) + sd(i) * met::trunc_moments(t, s).P;
    }

    if (method == ReorderMethod::FIC && i + 1 >= m) break;

    // Lines 7 to 15: add the placed variable to the conditioning set of each
    // remaining variable if it is among the m most correlated, and update the
    // conditional moments.
    for (arma::uword j = i + 1; j < d; ++j) {
      const arma::uword oj = perm(j);
      const double rho_i = std::fabs(C.at(oj, oi));

      bool changed = false;
      std::vector<arma::uword>& cj = cset[j];
      std::vector<double>&      mj = cmu[j];
      std::vector<double>&      sj = cstr[j];

      if (cj.size() < m) {
        cj.push_back(oi); mj.push_back(mu(i)); sj.push_back(rho_i);
        if (cj.size() == m) {
          vmin[j] = std::numeric_limits<double>::infinity(); kmin[j] = 0;
          for (arma::uword t = 0; t < sj.size(); ++t) {
            if (sj[t] < vmin[j]) { vmin[j] = sj[t]; kmin[j] = t; }
          }
        }
        changed = true;
      } else if (vmin[j] < rho_i) {
        cj[kmin[j]] = oi; mj[kmin[j]] = mu(i); sj[kmin[j]] = rho_i;
        vmin[j] = std::numeric_limits<double>::infinity(); kmin[j] = 0;
        for (arma::uword t = 0; t < sj.size(); ++t) {
          if (sj[t] < vmin[j]) { vmin[j] = sj[t]; kmin[j] = t; }
        }
        changed = true;
      }
      if (!changed) continue;


      double mu_j = 0.0, sd_j = 1.0;
      if (detail::cond_moments(C, oj, cj, mj, mu_j, sd_j)) {
        mu(j) = mu_j;
        sd(j) = sd_j;
      }
      // Otherwise keep the previous moments. They affect only the ordering.
    }
  }

  if (method != ReorderMethod::FIC) return perm;

  // FIC: every remaining variable is conditioned on the first m placed, so the
  // rest of the ordering is a single sort.
  const arma::uword placed = std::min<arma::uword>(m, d);
  if (placed >= d) return perm;

  std::vector<arma::uword> cfix(placed);
  std::vector<double>      mfix(placed);
  for (arma::uword q = 0; q < placed; ++q) { cfix[q] = perm(q); mfix[q] = mu(q); }

  const arma::uword nrem = d - placed;
  std::vector<arma::uword> rem(nrem);
  std::vector<double>      key(nrem);
  for (arma::uword t = 0; t < nrem; ++t) {
    const arma::uword oj = perm(placed + t);
    rem[t] = oj;
    double mu_j = 0.0, sd_j = 1.0;
    if (!detail::cond_moments(C, oj, cfix, mfix, mu_j, sd_j)) { mu_j = 0.0; sd_j = 1.0; }
    key[t] = met::lnNpr((as(oj) - mu_j) / sd_j, (bs(oj) - mu_j) / sd_j);
  }

  std::vector<arma::uword> ord(nrem);
  for (arma::uword t = 0; t < nrem; ++t) ord[t] = t;
  std::stable_sort(ord.begin(), ord.end(), [&](arma::uword x, arma::uword y) {
    return key[x] < key[y];
  });
  for (arma::uword t = 0; t < nrem; ++t) perm(placed + t) = rem[ord[t]];

  return perm;
}

// Stored-matrix overload.
arma::uvec reorder(const arma::mat& Sigma, const arma::vec& a,
                   const arma::vec& b, int m_nn, ReorderMethod method);

}  // namespace vecc
}  // namespace veccprobit

#endif  // VECCPROBIT_VECC_REORDER_H
