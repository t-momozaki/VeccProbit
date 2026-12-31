#ifndef VECCPROBIT_VECC_VECCHIA_H
#define VECCPROBIT_VECC_VECCHIA_H

// Vecchia approximation: the conditioning sets, and the conditional means and
// standard deviations given them.
//
// Implemented from Cao and Katzfuss (2025), Section 3.1 and Propositions 1 and
// 2, with the column formula of Schaefer, Katzfuss and Owhadi (2021) for the
// sparse inverse Cholesky factor.
//
// For d variables, let c(i) be the conditioning set of variable i, a subset of
// {0, ..., i-1} of size min(m_nn, i), and let cbar(i) = [i, c(i)]. Sigma^{-1}
// is approximated by V V^T with V upper triangular, where
//     V(cbar(i), i) = u / sqrt(u[0]),   u = Sigma(cbar(i), cbar(i))^{-1} e_1.
//
// It gives the conditional distribution of x_i given x_0, ..., x_{i-1}:
//     standard deviation  l_i = 1 / V(i, i)
//     mean                A(i, .) x,  A(i, j) = -V(j, i) / V(i, i) for j in c(i)
//
// Proposition 2 is printed with diag(l) and its inverse interchanged. The
// relation above is the one for which A is strictly lower triangular.
//
// Neighbors are ranked by |rho_ij|, not by the signed covariance as in
// Algorithm C.2. In Sigma = I + D Omega D, two locations with different
// responses have a negative covariance, and a strong negative correlation is
// as informative as a strong positive one.

#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "kdtree.h"
#include "oracle.h"

namespace veccprobit {
namespace vecc {

struct NeighborSets {
  std::vector<arma::uvec> c;     // c[i]: the conditioning set of i, ascending
  int                     m_nn;  // conditioning-set size
};

namespace detail {

// The k indices j < i with the largest |rho(i, j)|, in ascending order. Ties
// go to the smaller index. cand and strength are buffers reused across rows.
template <class Cov>
arma::uvec select_strongest_row(const Cov& S, const arma::vec& sd, arma::uword i,
                                arma::uword k, std::vector<arma::uword>& cand,
                                std::vector<double>& strength) {
  cand.resize(i);
  strength.resize(i);
  for (arma::uword j = 0; j < i; ++j) {
    cand[j] = j;
    const double den = sd(i) * sd(j);
    strength[j] = (den > 0.0) ? std::fabs(S.at(i, j) / den) : 0.0;
  }
  std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                   [&](arma::uword a, arma::uword b) {
                     if (strength[a] != strength[b])
                       return strength[a] > strength[b];
                     return a < b;
                   });
  cand.resize(k);
  std::sort(cand.begin(), cand.end());
  return arma::uvec(cand.data(), k);
}

}  // namespace detail

// Conditioning sets by a scan of all pairs: for each i, the min(m_nn, i)
// indices j < i with the largest |rho(i, j)|. m_nn is limited to d - 1, at
// which the approximation is exact.
//
// S is a covariance accessor (oracle.h).
template <class Cov>
NeighborSets find_nn_corr(const Cov& S, int m_nn) {
  const arma::uword d = S.n();

  NeighborSets nn;
  nn.c.resize(d);
  if (d == 0) { nn.m_nn = 0; return nn; }

  const arma::uword mmax = (d >= 2) ? (d - 1) : 1;
  arma::uword m = (m_nn < 1) ? 1u : static_cast<arma::uword>(m_nn);
  if (m > mmax) m = mmax;
  nn.m_nn = static_cast<int>(m);

  arma::vec sd(d);
  for (arma::uword i = 0; i < d; ++i) {
    const double v = S.diag(i);
    sd(i) = (std::isfinite(v) && v > 0.0) ? std::sqrt(v) : 0.0;
  }

  std::vector<arma::uword> cand;
  std::vector<double>      strength;

  for (arma::uword i = 0; i < d; ++i) {
    if (i == 0) { nn.c[0] = arma::uvec(); continue; }

    const arma::uword k = std::min<arma::uword>(m, i);

    if (k == i) {
      nn.c[i] = arma::regspace<arma::uvec>(0, i - 1);
      continue;
    }

    nn.c[i] = detail::select_strongest_row(S, sd, i, k, cand, strength);
  }

  return nn;
}

// Stored-matrix overload.
NeighborSets find_nn_corr(const arma::mat& Sigma, int m_nn);

namespace detail {

// Whether the accessor has scaled_loc(i, k), that is, holds locations.
template <class Cov, class = void>
struct has_scaled_loc : std::false_type {};

template <class Cov>
struct has_scaled_loc<
    Cov, std::void_t<decltype(std::declval<const Cov&>().scaled_loc(
             std::declval<arma::uword>(), std::declval<arma::uword>()))> >
    : std::true_type {};

}  // namespace detail

// The conditioning sets of find_nn_corr(), found faster when the accessor
// holds locations.
//
// For the kernels of this package, |rho_ij| decreases with a scaled distance,
// so the candidates are the nearest earlier locations, found with a kd-tree
// instead of a scan of all pairs. At large distances the correlation
// underflows to 0 and the locations tie. find_nn_corr() then takes the
// smallest indices, which need not be among the nearest locations, so a row
// with a tie at the boundary of its set is scanned in full.
template <class Cov>
NeighborSets neighbor_sets(const Cov& S, int m_nn) {
  if constexpr (detail::has_scaled_loc<Cov>::value) {
    const arma::uword d = S.n();

    NeighborSets nn;
    nn.c.resize(d);
    if (d == 0) { nn.m_nn = 0; return nn; }

    const arma::uword mmax = (d >= 2) ? (d - 1) : 1;
    arma::uword m = (m_nn < 1) ? 1u : static_cast<arma::uword>(m_nn);
    if (m > mmax) m = mmax;
    nn.m_nn = static_cast<int>(m);

    const arma::uword ndim = S.dim();
    KdTree tree([&S](arma::uword i, arma::uword k) { return S.scaled_loc(i, k); },
                d, ndim);

    arma::vec sd(d);
    for (arma::uword i = 0; i < d; ++i) {
      const double v = S.diag(i);
      sd(i) = (std::isfinite(v) && v > 0.0) ? std::sqrt(v) : 0.0;
    }

    // Extra candidates, because rounding can order nearly equal distances and
    // correlations differently.
    const arma::uword BUFFER = 8;

    std::vector<double>      q(ndim);
    std::vector<arma::uword> cand;
    std::vector<arma::uword> pick;
    std::vector<double>      str;

    for (arma::uword i = 0; i < d; ++i) {
      if (i == 0) { nn.c[0] = arma::uvec(); continue; }

      const arma::uword k = std::min<arma::uword>(m, i);
      if (k == i) {
        nn.c[i] = arma::regspace<arma::uvec>(0, i - 1);
        continue;
      }

      for (arma::uword t = 0; t < ndim; ++t) q[t] = S.scaled_loc(i, t);
      tree.ordered_knn(q.data(), k + BUFFER, i, cand);

      // The same expression as in select_strongest_row(), so that ties are the
      // same.
      str.resize(cand.size());
      for (std::size_t t = 0; t < cand.size(); ++t) {
        const arma::uword j   = cand[t];
        const double      den = sd(i) * sd(j);
        str[t] = (den > 0.0) ? std::fabs(S.at(i, j) / den) : 0.0;
      }

      pick.resize(cand.size());
      for (std::size_t t = 0; t < cand.size(); ++t)
        pick[t] = static_cast<arma::uword>(t);
      std::nth_element(pick.begin(), pick.begin() + k, pick.end(),
                       [&](arma::uword a, arma::uword b) {
                         if (str[a] != str[b]) return str[a] > str[b];
                         return cand[a] < cand[b];
                       });

      // If the weakest selected correlation equals the strongest one left out,
      // a location that is not a candidate can also tie with it.
      bool exact = true;
      if (cand.size() < i) {
        double s_kept = std::numeric_limits<double>::infinity();
        for (arma::uword t = 0; t < k; ++t)
          if (str[pick[t]] < s_kept) s_kept = str[pick[t]];
        if (s_kept == str[pick[k]]) exact = false;
      }

      if (!exact) {
        nn.c[i] = detail::select_strongest_row(S, sd, i, k, cand, str);
      } else {
        std::vector<arma::uword> ids(k);
        for (arma::uword t = 0; t < k; ++t) ids[t] = cand[pick[t]];
        std::sort(ids.begin(), ids.end());
        nn.c[i] = arma::uvec(ids.data(), k);
      }
    }

    return nn;
  } else {
    return find_nn_corr(S, m_nn);
  }
}

// The conditional standard deviations l and the coefficients A.
struct VecchiaFactor {
  arma::vec l;
  bool      ok;  // false if a block of Sigma was not numerically positive definite

  // A in compressed sparse row form: row i is in positions Aptr[i], ...,
  // Aptr[i+1] - 1 of Acol and Aval. It is stored by row because the sampling
  // uses one row at a time, whereas arma::sp_mat is stored by column.
  std::vector<arma::uword> Aptr;
  std::vector<arma::uword> Acol;
  std::vector<double>      Aval;
};

// Compute l and A in O(d m_nn^3) time. Only the blocks of Sigma on [i, c(i)]
// are read. If a block is not numerically positive definite, returns ok =
// false.
template <class Cov>
VecchiaFactor vecchia_factor(const Cov& S, const NeighborSets& nn) {
  const arma::uword d = S.n();

  VecchiaFactor f;
  f.ok = true;
  f.l.set_size(d);

  if (d == 0) return f;

  arma::uword nnz_c = 0;
  for (arma::uword i = 0; i < d; ++i) nnz_c += nn.c[i].n_elem;

  arma::uword pa = 0;

  f.Aptr.assign(d + 1, 0);
  f.Acol.resize(nnz_c);
  f.Aval.resize(nnz_c);

  arma::vec e1, u, w;
  arma::mat Sb, R;

  for (arma::uword i = 0; i < d; ++i) {
    const arma::uvec& ci = nn.c[i];
    const arma::uword k  = ci.n_elem + 1;

    arma::uvec cbar(k);
    cbar(0) = i;
    for (arma::uword t = 0; t < ci.n_elem; ++t) cbar(t + 1) = ci(t);

    Sb = S.block(cbar);

    e1.zeros(k);
    e1(0) = 1.0;

    // u = Sigma(cbar, cbar)^{-1} e_1 by a Cholesky factorization.
    // arma::solve() on the block itself would return an approximate solution
    // for a singular block without an error.
    if (!arma::chol(R, Sb)) { f.ok = false; break; }

    // A pivot of a singular block can round to a small positive number, so
    // that chol() succeeds.
    const double dmin = R.diag().min();
    const double dmax = R.diag().max();
    if (!std::isfinite(dmin) || dmin <= 1e-7 * dmax) { f.ok = false; break; }

    if (!arma::solve(w, arma::trimatl(R.t()), e1) ||
        !arma::solve(u, arma::trimatu(R),     w)) {
      f.ok = false;
      break;
    }

    const double u0 = u(0);                        // 1 / l_i^2
    if (!std::isfinite(u0) || u0 <= 0.0) { f.ok = false; break; }

    const double rt   = std::sqrt(u0);
    const double V_ii = rt;
    f.l(i) = 1.0 / V_ii;

    for (arma::uword t = 0; t < ci.n_elem; ++t) {
      const double Vji = u(t + 1) / rt;

      const double Aij = -Vji / V_ii;
      f.Acol[pa] = ci(t);
      f.Aval[pa] = Aij;
      ++pa;
    }
    f.Aptr[i + 1] = pa;
  }

  if (!f.ok) {
    f.l.ones();
    f.Aptr.assign(d + 1, 0);
    f.Acol.clear();
    f.Aval.clear();
    return f;
  }

  return f;
}

// Stored-matrix overload.
VecchiaFactor vecchia_factor(const arma::mat& Sigma, const NeighborSets& nn);

}  // namespace vecc
}  // namespace veccprobit

#endif  // VECCPROBIT_VECC_VECCHIA_H
