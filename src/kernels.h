// Correlation functions. The marginal variance is applied by the caller.
// Matrices are stored by column: locs[i + k * n] is coordinate k of location
// i.

#ifndef VECCPROBIT_KERNELS_H
#define VECCPROBIT_KERNELS_H

// The kernels and their parameters alpha. A new kernel must also be added to
// kernel_name_to_type() and kernel_eval() in kernels.cpp, to scaled_loc() in
// probit/kernel_cov.h and to R/kernels.R. If its correlation does not decrease
// with the scaled distance, neighbor_sets() in vecc/vecchia.h does not apply.
#define KERNEL_MATERN05     0  // Matern 0.5: c(range)
#define KERNEL_MATERN15     1  // Matern 1.5: c(range)
#define KERNEL_MATERN25     2  // Matern 2.5: c(range)
#define KERNEL_SQEXP_ISO    3  // squared exponential: c(range)
#define KERNEL_SQEXP_ANISO  4  // squared exponential: c(a_1, ..., a_d)
#define KERNEL_MATERN_ISO   5  // Matern: c(range, smoothness)
#define KERNEL_MATERN_ANISO 6  // Matern: c(range_1, ..., range_d, smoothness)

// The constant above for a kernel name such as "matern15".
int kernel_name_to_type(const char *name);

// The n x n correlation matrix of locs.
void compute_omega(const double *locs, int n, int d,
                   const double *alpha, int alpha_len,
                   int kernel_type, double *omega);

// The n x J matrix of correlations between locs and x_new.
void compute_omega_cross(const double *locs, int n,
                         const double *x_new, int J, int d,
                         const double *alpha, int alpha_len,
                         int kernel_type, double *omega_cross);

// The correlation between locations i and j.
double kernel_corr(const double *locs, int i, int j, int n, int d,
                   const double *alpha, int alpha_len, int kernel_type);

#endif  // VECCPROBIT_KERNELS_H
