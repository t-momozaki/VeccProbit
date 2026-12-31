// The function psi, its derivatives and the solver of tilting.h.

#include "tilting.h"
#include "oracle.h"
#include "../met/numerics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace veccprobit {
namespace vecc {

namespace {

const double NEG_INF = -std::numeric_limits<double>::infinity();

// The products A v and A^T u.
inline arma::vec A_mul(const VecchiaFactor& f, const arma::vec& v) {
  const arma::uword d = f.l.n_elem;
  arma::vec out(d, arma::fill::zeros);
  for (arma::uword i = 0; i < d; ++i) {
    double acc = 0.0;
    for (arma::uword k = f.Aptr[i]; k < f.Aptr[i + 1]; ++k)
      acc += f.Aval[k] * v(f.Acol[k]);
    out(i) = acc;
  }
  return out;
}

inline arma::vec At_mul(const VecchiaFactor& f, const arma::vec& u) {
  const arma::uword d = f.l.n_elem;
  arma::vec out(d, arma::fill::zeros);
  for (arma::uword i = 0; i < d; ++i) {
    const double ui = u(i);
    if (ui == 0.0) continue;
    for (arma::uword k = f.Aptr[i]; k < f.Aptr[i + 1]; ++k)
      out(f.Acol[k]) += f.Aval[k] * ui;
  }
  return out;
}

// Quantities at one theta that the gradient and the products H v share.
struct Work {
  arma::vec y;        // (x - A x) / l
  arma::vec Psi;
  arma::vec Psiplus;
  double    psi_val;
  bool      ok;
};

Work make_work(const arma::vec& x, const arma::vec& g, const VecchiaFactor& f,
               const arma::vec& a, const arma::vec& b, bool want_psi) {
  const arma::uword d = x.n_elem;
  Work w;
  w.ok = true;
  w.psi_val = 0.0;
  w.y.set_size(d);
  w.Psi.set_size(d);
  w.Psiplus.set_size(d);

  const arma::vec Ax = A_mul(f, x);

  for (arma::uword i = 0; i < d; ++i) {
    const double li = f.l(i);
    const double at = (a(i) - Ax(i)) / li;
    const double bt = (b(i) - Ax(i)) / li;
    w.y(i) = (x(i) - Ax(i)) / li;

    const double t = at - g(i);
    const double s = bt - g(i);

    const met::TruncMoments tm = met::trunc_moments(t, s);
    w.Psi(i)     = tm.P;
    w.Psiplus(i) = tm.v - 1.0;

    if (want_psi) {
      if (!std::isfinite(tm.w)) { w.psi_val = NEG_INF; w.ok = false; }
      if (w.ok) w.psi_val += tm.w - g(i) * w.y(i) + 0.5 * g(i) * g(i);
    }
    if (!std::isfinite(w.Psi(i)) || !std::isfinite(w.Psiplus(i))) w.ok = false;
  }
  return w;
}

// The gradient of psi, with P^T u = A^T (u / l) and Q^T u = u / l - A^T (u /
// l).
arma::vec grad_from(const Work& w, const arma::vec& g, const VecchiaFactor& f) {
  const arma::uword d = g.n_elem;
  const arma::vec gl  = g / f.l;                     // D_l^{-1} g
  const arma::vec Psil = w.Psi / f.l;                // D_l^{-1} Psi

  const arma::vec At_gl   = At_mul(f, gl);            // A^T D_l^{-1} g
  const arma::vec At_Psil = At_mul(f, Psil);         // A^T D_l^{-1} Psi

  arma::vec out(2 * d);
  out.head(d) = (At_gl - gl) + At_Psil;
  out.tail(d) = g - w.y + w.Psi;
  return out;
}

// The product H v for v = [v1; v2], with z = P v1 + v2:
//   P^T (Psi+ z) - Q^T v2
//   -Q v1 + Psi+ z + v2
arma::vec hess_from(const Work& w, const arma::vec& v, const VecchiaFactor& f) {
  const arma::uword d = f.l.n_elem;
  const arma::vec v1 = v.head(d);
  const arma::vec v2 = v.tail(d);

  const arma::vec Av1 = A_mul(f, v1);
  const arma::vec Pv1 = Av1 / f.l;                   // P v1
  const arma::vec z   = Pv1 + v2;
  const arma::vec pz  = w.Psiplus % z;               // Psi+ .* z

  const arma::vec pzl   = pz / f.l;
  const arma::vec At_pz = At_mul(f, pzl);            // P^T (Psi+ .* z)

  const arma::vec v2l    = v2 / f.l;
  const arma::vec At_v2l = At_mul(f, v2l);
  const arma::vec Qt_v2  = v2l - At_v2l;             // Q^T v2

  const arma::vec Qv1 = (v1 - Av1) / f.l;            // Q v1

  arma::vec out(2 * d);
  out.head(d) = At_pz - Qt_v2;
  out.tail(d) = -Qv1 + pz + v2;
  return out;
}

// MINRES (Paige and Saunders) for H x = b, where H is symmetric and
// Hv(v) returns H v. Stops when ||b - H x|| <= rtol ||b|| or after maxit
// iterations.
template <class Matvec>
arma::vec minres_solve(const Matvec& Hv, const arma::vec& b,
                       double rtol, int maxit) {
  const arma::uword n = b.n_elem;
  arma::vec x(n, arma::fill::zeros);
  const double beta1 = arma::norm(b, 2);
  if (beta1 == 0.0 || maxit <= 0) return x;

  const double eps = std::numeric_limits<double>::epsilon();
  double oldb = 0.0, beta = beta1, dbar = 0.0, epsln = 0.0;
  double phibar = beta1, cs = -1.0, sn = 0.0;

  arma::vec r1 = b, r2 = b, y = b, v(n);
  arma::vec w(n, arma::fill::zeros), w1(n, arma::fill::zeros),
            w2(n, arma::fill::zeros);

  for (int itn = 0; itn < maxit; ++itn) {
    v = y / beta;                                  // Lanczos vector
    y = Hv(v);
    if (itn > 0) y -= (beta / oldb) * r1;
    const double alfa = arma::dot(v, y);
    y -= (alfa / beta) * r2;
    r1 = r2;
    r2 = y;
    oldb = beta;
    beta = arma::norm(y, 2);

    // Apply the previous Givens rotation, then form and apply the next one.
    const double oldeps = epsln;
    const double delta  = cs * dbar + sn * alfa;
    const double gbar   = sn * dbar - cs * alfa;
    epsln =  sn * beta;
    dbar  = -cs * beta;

    double gamma = std::sqrt(gbar * gbar + beta * beta);
    gamma = std::max(gamma, eps);
    cs = gbar / gamma;
    sn = beta / gamma;
    const double phi = cs * phibar;
    phibar = sn * phibar;                           // ||b - H x||

    w1 = w2;
    w2 = w;
    w  = (v - oldeps * w1 - delta * w2) / gamma;
    x += phi * w;

    if (phibar <= rtol * beta1) break;
    if (beta <= eps) break;                         // x is the exact solution
  }
  return x;
}

}  // anonymous namespace


double psi(const arma::vec& x, const arma::vec& g, const VecchiaFactor& f,
           const arma::vec& a, const arma::vec& b) {
  Work w = make_work(x, g, f, a, b, /*want_psi=*/true);
  return w.ok ? w.psi_val : NEG_INF;
}

arma::vec gradpsi(const arma::vec& theta, const VecchiaFactor& f,
                  const arma::vec& a, const arma::vec& b) {
  const arma::uword d = f.l.n_elem;
  Work w = make_work(theta.head(d), theta.tail(d), f, a, b, /*want_psi=*/false);
  return grad_from(w, theta.tail(d), f);
}

arma::vec hess_mult(const arma::vec& theta, const arma::vec& v,
                    const VecchiaFactor& f,
                    const arma::vec& a, const arma::vec& b) {
  const arma::uword d = f.l.n_elem;
  Work w = make_work(theta.head(d), theta.tail(d), f, a, b, /*want_psi=*/false);
  return hess_from(w, v, f);
}


VeccTilting prepare_from_factor(VecchiaFactor f, const arma::vec& a,
                                const arma::vec& b, const NeighborSets& nn,
                                bool tilt, const TiltingControl& ctrl) {
  const arma::uword d = a.n_elem;

  VeccTilting s;
  s.nn        = nn;
  s.a         = a;
  s.b         = b;
  s.tilted    = tilt;
  s.psistar   = 0.0;
  s.iters     = 0;
  s.grad_norm = 0.0;
  s.x_star.zeros(d);
  s.gamma.zeros(d);
  s.perm = (d == 0) ? arma::uvec()
                    : arma::regspace<arma::uvec>(0, d - 1);

  s.f = std::move(f);
  if (!s.f.ok) { s.converged = false; return s; }

  if (!tilt || d == 0) {
    s.converged = true;
    return s;
  }

  // Truncated Newton method for grad psi = 0 (tilting.h), from x = gamma = 0.
  arma::vec theta(2 * d, arma::fill::zeros);

  // The gradient at th. Returns false if it is not finite.
  auto grad_at = [&](const arma::vec& th, Work& w, arma::vec& gp) -> bool {
    w = make_work(th.head(d), th.tail(d), s.f, a, b, /*want_psi=*/false);
    if (!w.ok) return false;
    gp = grad_from(w, th.tail(d), s.f);
    return gp.is_finite();
  };

  Work      w;
  arma::vec gp;
  if (!grad_at(theta, w, gp)) { s.converged = false; return s; }
  double gnorm = arma::norm(gp, "inf");
  double merit = 0.5 * arma::dot(gp, gp);

  const double c1 = 1e-4;   // Armijo constant
  bool ok = false;
  for (int it = 0; it < ctrl.maxit; ++it) {
    s.iters = it;
    if (gnorm < ctrl.ftol) { ok = true; break; }

    // Newton direction.
    auto Hv = [&](const arma::vec& vv) { return hess_from(w, vv, s.f); };
    arma::vec delta = minres_solve(Hv, -gp, ctrl.eta, ctrl.inner_maxit);

    // The derivative of ||grad psi||^2 / 2 along delta.
    arma::vec Hdelta = Hv(delta);
    double dm = arma::dot(gp, Hdelta);
    if (!std::isfinite(dm) || dm >= 0.0) {
      // Not a descent direction: use the steepest descent direction -H grad
      // psi.
      delta  = -Hv(gp);
      Hdelta = Hv(delta);
      dm     = arma::dot(gp, Hdelta);
      if (!std::isfinite(dm) || dm >= 0.0) break;
    }

    // Halve the step until the decrease is sufficient.
    double step = 1.0;
    arma::vec theta_new, gp_new;
    Work   w_new;
    double merit_new = 0.0, gnorm_new = 0.0;
    bool   ls_ok = false;
    for (int ls = 0; ls < ctrl.max_ls; ++ls) {
      theta_new = theta + step * delta;
      if (grad_at(theta_new, w_new, gp_new)) {
        merit_new = 0.5 * arma::dot(gp_new, gp_new);
        if (merit_new <= merit + c1 * step * dm) {
          gnorm_new = arma::norm(gp_new, "inf");
          ls_ok = true;
          break;
        }
      }
      step *= 0.5;
    }
    if (!ls_ok) break;

    theta = theta_new;
    w     = w_new;
    gp    = gp_new;
    merit = merit_new;
    gnorm = gnorm_new;
  }
  if (gnorm < ctrl.ftol) ok = true;

  s.x_star    = theta.head(d);
  s.gamma     = theta.tail(d);
  s.grad_norm = gnorm;
  s.converged = ok;

  s.psistar = psi(s.x_star, s.gamma, s.f, a, b);
  if (!std::isfinite(s.psistar)) s.converged = false;

  return s;
}

// Overloads for a stored covariance matrix.

VeccTilting prepare(const arma::mat& Sigma, const arma::vec& a,
                    const arma::vec& b, const NeighborSets& nn, bool tilt,
                    const TiltingControl& ctrl) {
  return prepare(DenseCov(Sigma), a, b, nn, tilt, ctrl);
}

VeccTilting prepare(const arma::mat& Sigma, const arma::vec& a,
                    const arma::vec& b, int m_nn, bool tilt,
                    const TiltingControl& ctrl) {
  return prepare(DenseCov(Sigma), a, b, m_nn, tilt, ctrl);
}

VeccTilting prepare_cached(const arma::mat& Sigma, const arma::vec& a,
                           const arma::vec& b, int m_nn, bool tilt,
                           ReorderMethod rm, VeccStructure* st,
                           const TiltingControl& ctrl) {
  return prepare_cached(DenseCov(Sigma), a, b, m_nn, tilt, rm, st, ctrl);
}

VeccTilting prepare_reordered(const arma::mat& Sigma, const arma::vec& a,
                              const arma::vec& b, int m_nn, bool tilt,
                              ReorderMethod rm, const TiltingControl& ctrl) {
  return prepare_reordered(DenseCov(Sigma), a, b, m_nn, tilt, rm, ctrl);
}

}  // namespace vecc
}  // namespace veccprobit
