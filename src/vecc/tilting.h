#ifndef VECCPROBIT_VECC_TILTING_H
#define VECCPROBIT_VECC_TILTING_H

// Minimax exponential tilting (Botev, 2017) for the Vecchia approximation.
//
// Implemented from Cao and Katzfuss (2025), Section 4 (Propositions 4 and 5)
// and Algorithm 2.
//
// In the notation of vecchia.h, let D_l = diag(l), mu = A x and
//     at = (a - mu) / l,   bt = (b - mu) / l,   y = (x - mu) / l
//     P  = D_l^{-1} A,     Q  = D_l^{-1} (I - A)
//
// These do not include -gamma, unlike the quantities of Algorithm 1. The log
// of the integrand is
//     psi(x, gamma) = sum_i [ log{Phi(bt_i - gamma_i) - Phi(at_i - gamma_i)}
//                             - gamma_i y_i + gamma_i^2 / 2 ].
//
// Let Psi_i be the mean of a standard normal variable truncated to (at_i -
// gamma_i, bt_i - gamma_i), and Psi+_i its variance minus 1. By Proposition 5,
//     dpsi/dx     = -Q^T gamma + P^T Psi
//     dpsi/dgamma = gamma - y + Psi
//
//     H = [ P^T Psi+ P      ,  -Q^T + P^T Psi+ ]
//         [ -Q + Psi+ P     ,   I + Psi+       ]
//
// psi is concave in x and convex in gamma (Proposition 4), so a solution of
// grad psi = 0 is a saddle point.
//
// The solver is a truncated Newton method. Each step solves H delta = -grad
// psi inexactly by MINRES, which allows H to be indefinite and uses only
// products H v, and then backtracks on ||grad psi||^2 / 2. A is sparse, so
// each product costs O(d m_nn) for d variables. Minimizing ||grad psi||^2 / 2
// directly would square the condition number of H, which is large when sigma2
// is large.
//
// The constraints a <= x <= b are not imposed, because every solution
// satisfies them: dpsi/dgamma = 0 gives y_i = gamma_i + Psi_i, which lies
// between at_i and bt_i.

#include <RcppArmadillo.h>
#include "oracle.h"
#include "vecchia.h"
#include "reorder.h"
#include "structure.h"

namespace veccprobit {
namespace vecc {

struct TiltingControl {
  double ftol        = 1e-6;   // convergence tolerance on ||grad psi||_inf
  int    maxit       = 500;    // maximum number of Newton steps
  int    max_ls      = 30;     // maximum number of step halvings
  double eta         = 0.1;    // relative tolerance of MINRES
  int    inner_maxit = 200;    // maximum number of MINRES iterations per step
};

// The factor and the tilting parameter used by the estimators. The variables
// are in the order given by perm, so quantities in the original order, such as
// the cross-covariances to a test location, must be permuted first.
struct VeccTilting {
  NeighborSets  nn;
  VecchiaFactor f;         // A and l
  arma::uvec    perm;      // perm(k) = original index at position k
  arma::vec     a, b;      // integration limits
  arma::vec     x_star;    // x at the saddle point
  arma::vec     gamma;     // tilting parameter; 0 for VSOV
  double        psistar;   // psi at (x_star, gamma)
  bool          tilted;    // false for VSOV
  bool          converged; // false if the factor is unusable or the solver failed
  int           iters;
  double        grad_norm; // ||grad psi||_inf at (x_star, gamma)
};


// psi(x, gamma), or -Inf if an interval has probability 0.
double psi(const arma::vec& x, const arma::vec& gamma,
           const VecchiaFactor& f, const arma::vec& a, const arma::vec& b);

// The gradient of psi at theta = [x; gamma], of length 2d.
arma::vec gradpsi(const arma::vec& theta, const VecchiaFactor& f,
                  const arma::vec& a, const arma::vec& b);

// The product H v at theta, without forming H.
arma::vec hess_mult(const arma::vec& theta, const arma::vec& v,
                    const VecchiaFactor& f,
                    const arma::vec& a, const arma::vec& b);


// Solve for gamma given the factor f; tilt = false gives VSOV. perm is set to
// the identity. If the factor is unusable or the solver does not converge,
// converged is false.
VeccTilting prepare_from_factor(VecchiaFactor f, const arma::vec& a,
                                const arma::vec& b, const NeighborSets& nn,
                                bool tilt,
                                const TiltingControl& ctrl = TiltingControl{});

// The same from a covariance accessor S (oracle.h) and conditioning sets nn.
template <class Cov>
VeccTilting prepare(const Cov& S, const arma::vec& a, const arma::vec& b,
                    const NeighborSets& nn, bool tilt,
                    const TiltingControl& ctrl = TiltingControl{}) {
  return prepare_from_factor(vecchia_factor(S, nn), a, b, nn, tilt, ctrl);
}

// Stored-matrix overload.
VeccTilting prepare(const arma::mat& Sigma, const arma::vec& a,
                    const arma::vec& b, const NeighborSets& nn, bool tilt,
                    const TiltingControl& ctrl = TiltingControl{});

// The same, with the conditioning sets computed from S in the given order.
template <class Cov>
VeccTilting prepare(const Cov& S, const arma::vec& a, const arma::vec& b,
                    int m_nn, bool tilt,
                    const TiltingControl& ctrl = TiltingControl{}) {
  return prepare(S, a, b, find_nn_corr(S, m_nn), tilt, ctrl);
}

// Stored-matrix overload.
VeccTilting prepare(const arma::mat& Sigma, const arma::vec& a,
                    const arma::vec& b, int m_nn, bool tilt,
                    const TiltingControl& ctrl = TiltingControl{});

// Algorithm 2, steps 1 to 5: ordering, conditioning sets, factor and tilting
// parameter.
//
// If st is given and valid, its ordering and conditioning sets are used. If it
// is given but not valid, it is filled with the ones chosen here. With nullptr
// they are chosen from S.
//
// If the tilting solver does not converge, the result is the VSOV one, with
// tilted = false.
template <class Cov>
VeccTilting prepare_cached(const Cov& S, const arma::vec& a, const arma::vec& b,
                           int m_nn, bool tilt, ReorderMethod rm,
                           VeccStructure* st,
                           const TiltingControl& ctrl = TiltingControl{}) {
  arma::uvec   p;
  NeighborSets nn;

  if (st != nullptr && st->valid) {
    p  = st->perm;
    nn = st->nn;
  } else {
    p = reorder(S, a, b, m_nn, rm);
  }

  // Sp holds p by reference.
  const PermutedCov<Cov> Sp(S, p);
  const arma::vec        ap = a(p);
  const arma::vec        bp = b(p);

  if (st == nullptr || !st->valid) {
    nn = neighbor_sets(Sp, m_nn);
    if (st != nullptr) {
      st->perm  = p;
      st->nn    = nn;
      st->valid = true;
    }
  }

  VeccTilting s = prepare(Sp, ap, bp, nn, tilt, ctrl);
  if (!s.converged && tilt) {
    s = prepare(Sp, ap, bp, nn, /*tilt=*/false, ctrl);
  }
  s.perm = p;
  return s;
}

// Stored-matrix overload.
VeccTilting prepare_cached(const arma::mat& Sigma, const arma::vec& a,
                           const arma::vec& b, int m_nn, bool tilt,
                           ReorderMethod rm, VeccStructure* st,
                           const TiltingControl& ctrl = TiltingControl{});

// prepare_cached() without a stored structure.
template <class Cov>
VeccTilting prepare_reordered(const Cov& S, const arma::vec& a,
                              const arma::vec& b, int m_nn, bool tilt,
                              ReorderMethod rm,
                              const TiltingControl& ctrl = TiltingControl{}) {
  return prepare_cached(S, a, b, m_nn, tilt, rm, nullptr, ctrl);
}

// Stored-matrix overload.
VeccTilting prepare_reordered(const arma::mat& Sigma, const arma::vec& a,
                              const arma::vec& b, int m_nn, bool tilt,
                              ReorderMethod rm,
                              const TiltingControl& ctrl = TiltingControl{});

}  // namespace vecc
}  // namespace veccprobit

#endif  // VECCPROBIT_VECC_TILTING_H
