// The functions of numerics.h.
//
// Phi is computed with std::erfc and its inverse with a rational
// approximation. Rmath is used in the far tails, where the results would
// underflow.

#include "numerics.h"

#include <Rmath.h>
#include <cmath>
#include <limits>

namespace veccprobit {
namespace met {

static const double NEG_INF = -std::numeric_limits<double>::infinity();

namespace {

constexpr double INV_SQRT2 = 0.70710678118654752440;  // 1/sqrt(2)
constexpr double SQRT_2PI  = 2.50662827463100050242;   // sqrt(2*pi)
constexpr double CDF_GUARD = 37.0;   // use Rmath for log Phi(x) if x <= -CDF_GUARD
constexpr double LOG_UF    = 680.0;  // use Rmath for the inverse if log p <= -LOG_UF

// Phi(x) and 1 - Phi(x).
inline double Phi(double x)  { return 0.5 * std::erfc(-x * INV_SQRT2); }
inline double Phibar(double x) { return 0.5 * std::erfc(x * INV_SQRT2); }

// log Phi(x) and log{1 - Phi(x)}.
inline double log_Phi(double x) {
  if (x >= 0.0)        return std::log1p(-Phibar(x));
  if (x > -CDF_GUARD)  return std::log(Phi(x));
  return R::pnorm5(x, 0.0, 1.0, /*lower=*/1, /*log=*/1);
}
inline double log_Phibar(double x) { return log_Phi(-x); }

// The inverse of Phi: the approximation of Acklam followed by one step of
// Halley's method, which is skipped where exp(x^2 / 2) would overflow.
inline double qnorm_lin(double p) {
  static const double a1 = -3.969683028665376e+01, a2 = 2.209460984245205e+02,
                      a3 = -2.759285104469687e+02, a4 = 1.383577518672690e+02,
                      a5 = -3.066479806614716e+01, a6 = 2.506628277459239e+00;
  static const double b1 = -5.447609879822406e+01, b2 = 1.615858368580409e+02,
                      b3 = -1.556989798598866e+02, b4 = 6.680131188771972e+01,
                      b5 = -1.328068155288572e+01;
  static const double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01,
                      c3 = -2.400758277161838e+00, c4 = -2.549732539343734e+00,
                      c5 = 4.374664141464968e+00,  c6 = 2.938163982698783e+00;
  static const double d1 = 7.784695709041462e-03, d2 = 3.224671290700398e-01,
                      d3 = 2.445134137142996e+00, d4 = 3.754408661907416e+00;
  const double plow = 0.02425, phigh = 1.0 - plow;
  double x;
  if (p < plow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  } else if (p <= phigh) {
    const double q = p - 0.5, r = q * q;
    x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
        (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  } else {
    const double q = std::sqrt(-2.0 * std::log1p(-p));
    x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
         ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  if (std::fabs(x) < 37.0) {
    const double e = Phi(x) - p;
    const double u = e * SQRT_2PI * std::exp(0.5 * x * x);
    x -= u / (1.0 + 0.5 * x * u);
  }
  return x;
}

// q such that log Phi(q) = lq. Near lq = 0 the upper tail is used, because
// exp(lq) loses digits near 1.
inline double qnorm_lower_log(double lq) {
  if (lq <= -LOG_UF)  return R::qnorm5(lq, 0.0, 1.0, /*lower=*/1, /*log=*/1);
  if (lq >= -1e-9)    return -qnorm_lin(-std::expm1(lq));
  return qnorm_lin(std::exp(lq));
}
// q such that log{1 - Phi(q)} = lq.
inline double qnorm_upper_log(double lq) { return -qnorm_lower_log(lq); }

}  // anonymous namespace

double log_diff_exp(double a, double b) {
  if (a < b) return std::numeric_limits<double>::quiet_NaN();
  if (a == b) return NEG_INF;
  if (!std::isfinite(a)) return a;
  return a + std::log(-std::expm1(b - a));
}

double log_sum_exp(double a, double b) {
  if (!std::isfinite(a) && a < 0) return b;
  if (!std::isfinite(b) && b < 0) return a;
  const double m = std::max(a, b);
  return m + std::log1p(std::exp(std::min(a, b) - m));
}

// Each case uses the tail in which the interval lies, which avoids subtracting
// two numbers close to 1.
double lnNpr(double a, double b) {
  if (!(a < b)) return NEG_INF;
  if (!std::isfinite(a)) return log_Phi(b);
  if (!std::isfinite(b)) return log_Phibar(a);
  if (a > 0.0) {
    const double la = log_Phibar(a);
    const double lb = log_Phibar(b);
    return la + std::log1p(-std::exp(lb - la));
  } else if (b < 0.0) {
    const double la = log_Phi(a);
    const double lb = log_Phi(b);
    return lb + std::log1p(-std::exp(la - lb));
  } else {
    return std::log1p(-Phi(a) - Phibar(b));
  }
}

arma::vec lnNpr(const arma::vec& a, const arma::vec& b) {
  const arma::uword n = a.n_elem;
  arma::vec out(n);
  for (arma::uword i = 0; i < n; ++i) out(i) = lnNpr(a(i), b(i));
  return out;
}

TruncMoments trunc_moments(double a, double b) {
  TruncMoments tm;
  tm.w = lnNpr(a, b);
  tm.pl = std::isfinite(a) ? std::exp(-0.5 * a * a - LOG_SQRT_2PI - tm.w) : 0.0;
  tm.pu = std::isfinite(b) ? std::exp(-0.5 * b * b - LOG_SQRT_2PI - tm.w) : 0.0;
  tm.P = tm.pl - tm.pu;
  double v = 1.0
             + (std::isfinite(a) ? a * tm.pl : 0.0)
             - (std::isfinite(b) ? b * tm.pu : 0.0)
             - tm.P * tm.P;
  tm.v = (v > 0.0) ? v : 0.0;
  return tm;
}

double norminvp1(double p, double l, double u) {
  if (!(l < u)) return l;
  if (p <= 0.0) return l;
  if (p >= 1.0) return u;
  const double lnp = std::log(p);
  if (u <= 0.0) {
    const double lq = log_sum_exp(log_Phi(l), lnp + lnNpr(l, u));
    return qnorm_lower_log(lq);
  } else if (l >= 0.0) {
    const double lqbar = log_diff_exp(log_Phibar(l), lnp + lnNpr(l, u));
    return qnorm_upper_log(lqbar);
  } else {
    const double Pl = Phi(l);
    const double Pu = Phi(u);
    return qnorm_lin(Pl + p * (Pu - Pl));
  }
}

arma::vec norminvp(const arma::vec& p, const arma::vec& l, const arma::vec& u) {
  const arma::uword n = p.n_elem;
  arma::vec out(n);
  for (arma::uword i = 0; i < n; ++i) out(i) = norminvp1(p(i), l(i), u(i));
  return out;
}

// The cases are those of lnNpr().
double norminvp1_w(double p, double l, double u, double& w) {
  if (!(l < u)) { w = NEG_INF; return l; }
  const double lnp = std::log(p);
  if (!std::isfinite(l)) {
    w = log_Phi(u);
    if (p <= 0.0) return l;
    if (p >= 1.0) return u;
    return qnorm_lower_log(lnp + w);
  }
  if (!std::isfinite(u)) {
    w = log_Phibar(l);
    if (p <= 0.0) return l;
    if (p >= 1.0) return u;
    return qnorm_upper_log(log_diff_exp(w, lnp + w));
  }
  if (l > 0.0) {
    const double lPbl = log_Phibar(l);
    const double lPbu = log_Phibar(u);
    w = lPbl + std::log1p(-std::exp(lPbu - lPbl));
    if (p <= 0.0) return l;
    if (p >= 1.0) return u;
    return qnorm_upper_log(log_diff_exp(lPbl, lnp + w));
  } else if (u < 0.0) {
    const double lPl = log_Phi(l);
    const double lPu = log_Phi(u);
    w = lPu + std::log1p(-std::exp(lPl - lPu));
    if (p <= 0.0) return l;
    if (p >= 1.0) return u;
    return qnorm_lower_log(log_sum_exp(lPl, lnp + w));
  } else {
    const double Pl  = Phi(l);
    const double Pbu = Phibar(u);
    w = std::log1p(-Pl - Pbu);
    if (p <= 0.0) return l;
    if (p >= 1.0) return u;
    return qnorm_lin(Pl + p * (1.0 - Pbu - Pl));
  }
}

}  // namespace met
}  // namespace veccprobit
