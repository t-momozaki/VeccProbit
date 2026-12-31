// Correlation functions. z below is the distance divided by the range. The
// range parameter of the Matern kernels is the usual length scale divided by
// sqrt(2 nu).

// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <cstring>
#include <Rmath.h>
#include "kernels.h"

using namespace std;
using namespace Rcpp;


// Matern 0.5: exp(-z)
static double matern05_cor(double scaled_dist)
{
    if (scaled_dist == 0.0) return 1.0;
    return exp(-scaled_dist);
}

// Matern 1.5: (1 + z) exp(-z)
static double matern15_cor(double scaled_dist)
{
    if (scaled_dist == 0.0) return 1.0;
    return (1.0 + scaled_dist) * exp(-scaled_dist);
}

// Matern 2.5: (1 + z + z^2/3) exp(-z)
static double matern25_cor(double scaled_dist)
{
    if (scaled_dist == 0.0) return 1.0;
    return (1.0 + scaled_dist + scaled_dist * scaled_dist / 3.0) * exp(-scaled_dist);
}

// Squared exponential: exp(-z^2 / 2)
static double sqexp_cor(double scaled_dist)
{
    if (scaled_dist == 0.0) return 1.0;
    return exp(-0.5 * scaled_dist * scaled_dist);
}

// The Matern correlation at a small distance z, by the series
//   sum_{0 <= k < nu} (z^2/4)^k / {k! (1 - nu)(2 - nu)...(k - nu)}.
// It is used only where K_nu(z) overflows. The omitted terms are of relative
// order z^(2 nu), which is far below double precision there.
static double matern_small_distance_cor(double z, double nu)
{
    const double q = 0.25 * z * z;
    double term = 1.0;
    double sum  = 1.0;
    for (int k = 1; k < nu; k++) {
        term *= q / (k * (k - nu));
        sum  += term;
        if (fabs(term) < 1e-17) break;
    }
    return sum;
}

// Matern with smoothness nu: 2^(1 - nu) / Gamma(nu) z^nu K_nu(z). The R
// functions limit nu to 100, because z^nu can overflow for larger values.
static double matern_general_cor(double scaled_dist, double nu)
{
    if (scaled_dist == 0.0) return 1.0;

    if (nu == 0.5) return matern05_cor(scaled_dist);
    if (nu == 1.5) return matern15_cor(scaled_dist);
    if (nu == 2.5) return matern25_cor(scaled_dist);

    double z = scaled_dist;

    if (z > 700.0) return 0.0;

    double c1 = pow(2.0, 1.0 - nu) / R::gammafn(nu);
    // bessel_k() with 2.0 returns exp(z) K_nu(z), which does not underflow.
    double bk = R::bessel_k(z, nu, 2.0);
    if (!R_FINITE(bk)) return matern_small_distance_cor(z, nu);
    double result = c1 * pow(z, nu) * exp(-z) * bk;

    // Rounding can give a value slightly above 1.
    if (result > 1.0) result = 1.0;
    if (result < 0.0) result = 0.0;

    return result;
}



int kernel_name_to_type(const char *name)
{
    if (strcmp(name, "exponential") == 0 || strcmp(name, "matern05") == 0)
        return KERNEL_MATERN05;
    if (strcmp(name, "matern15") == 0 || strcmp(name, "matern15_isotropic") == 0)
        return KERNEL_MATERN15;
    if (strcmp(name, "matern25") == 0 || strcmp(name, "matern25_isotropic") == 0)
        return KERNEL_MATERN25;
    if (strcmp(name, "sqexp") == 0 || strcmp(name, "squared_exponential") == 0)
        return KERNEL_SQEXP_ISO;
    if (strcmp(name, "sqexp_aniso") == 0 || strcmp(name, "squared_exponential_aniso") == 0)
        return KERNEL_SQEXP_ANISO;
    if (strcmp(name, "matern_isotropic") == 0 || strcmp(name, "matern") == 0)
        return KERNEL_MATERN_ISO;
    if (strcmp(name, "matern_anisotropic") == 0)
        return KERNEL_MATERN_ANISO;
    Rcpp::stop("Unknown kernel: %s", name);
    return -1;
}


// The correlation between location idx1 of loc1_cols, which has n1 rows, and
// location idx2 of loc2_cols, which has n2 rows.

static double kernel_eval(const double *loc1_cols, const double *loc2_cols,
                          int idx1, int idx2, int n1, int n2, int d,
                          const double *alpha, int alpha_len, int kernel_type)
{
    if (kernel_type == KERNEL_SQEXP_ANISO) {
        double sq_sum = 0.0;
        for (int k = 0; k < d; k++) {
            double diff = loc1_cols[idx1 + k * n1] - loc2_cols[idx2 + k * n2];
            sq_sum += alpha[k] * alpha[k] * diff * diff;
        }
        return exp(-sq_sum);
    }

    if (kernel_type == KERNEL_MATERN_ANISO) {
        double sq_sum = 0.0;
        for (int k = 0; k < d; k++) {
            double diff = loc1_cols[idx1 + k * n1] - loc2_cols[idx2 + k * n2];
            sq_sum += diff * diff / (alpha[k] * alpha[k]);
        }
        double nu = alpha[alpha_len - 1];
        return matern_general_cor(sqrt(sq_sum), nu);
    }

    double dd = 0.0;
    for (int k = 0; k < d; k++) {
        double diff = loc1_cols[idx1 + k * n1] - loc2_cols[idx2 + k * n2];
        dd += diff * diff;
    }
    double dist = sqrt(dd);

    if (kernel_type == KERNEL_MATERN_ISO) {
        double scaled = dist / alpha[0];
        double nu = alpha[1];
        return matern_general_cor(scaled, nu);
    }

    double scaled = dist / alpha[0];
    switch (kernel_type) {
        case KERNEL_MATERN05:  return matern05_cor(scaled);
        case KERNEL_MATERN15:  return matern15_cor(scaled);
        case KERNEL_MATERN25:  return matern25_cor(scaled);
        case KERNEL_SQEXP_ISO: return sqexp_cor(scaled);
        default: return 0.0;
    }
}



void compute_omega(const double *locs, int n, int d,
                   const double *alpha, int alpha_len,
                   int kernel_type, double *omega)
{
    for (int j = 0; j < n; j++) {
        for (int i = j; i < n; i++) {
            double val = kernel_eval(locs, locs, i, j, n, n, d,
                                     alpha, alpha_len, kernel_type);
            omega[i + j * n] = val;
            omega[j + i * n] = val;
        }
    }
}


double kernel_corr(const double *locs, int i, int j, int n, int d,
                   const double *alpha, int alpha_len, int kernel_type)
{
    return kernel_eval(locs, locs, i, j, n, n, d, alpha, alpha_len, kernel_type);
}



void compute_omega_cross(const double *locs, int n,
                         const double *x_new, int J, int d,
                         const double *alpha, int alpha_len,
                         int kernel_type, double *omega_cross)
{
    for (int j = 0; j < J; j++) {
        for (int i = 0; i < n; i++) {
            omega_cross[i + j * n] = kernel_eval(locs, x_new, i, j, n, J, d,
                                                  alpha, alpha_len, kernel_type);
        }
    }
}



// [[Rcpp::export]]
NumericMatrix compute_omega_r(NumericMatrix locs, NumericVector alpha,
                              std::string cov_name)
{
    int n = locs.nrow();
    int d = locs.ncol();
    int kernel_type = kernel_name_to_type(cov_name.c_str());
    NumericMatrix omega(n, n);
    compute_omega(locs.begin(), n, d, alpha.begin(), alpha.size(),
                  kernel_type, omega.begin());
    return omega;
}

// [[Rcpp::export]]
NumericMatrix compute_omega_cross_r(NumericMatrix locs, NumericMatrix x_new,
                                     NumericVector alpha, std::string cov_name)
{
    int n = locs.nrow();
    int J = x_new.nrow();
    int d = locs.ncol();
    int kernel_type = kernel_name_to_type(cov_name.c_str());
    NumericMatrix omega_cross(n, J);
    compute_omega_cross(locs.begin(), n, x_new.begin(), J, d,
                        alpha.begin(), alpha.size(), kernel_type, omega_cross.begin());
    return omega_cross;
}
