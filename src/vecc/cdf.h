#ifndef VECCPROBIT_VECC_CDF_H
#define VECCPROBIT_VECC_CDF_H

// The VMET and VSOV estimators of log P(a <= X <= b) for X ~ N(0, Sigma),
// following Algorithm 2 of Cao and Katzfuss (2025).
//
// The estimate is the average of the integrand (integrand.h) over quasi-Monte
// Carlo points. The points are randomized 12 times, and the spread over the
// randomizations gives the standard error. The sums are computed on the log
// scale to avoid underflow.
//
// The estimate targets the probability under the covariance matrix implied by
// the Vecchia approximation, which equals Sigma when m_nn >= d - 1 for d
// variables.

#include <RcppArmadillo.h>
#include "../met/result.h"
#include "tilting.h"
#include "reorder.h"

namespace veccprobit {
namespace vecc {

// From a factor and tilting parameter that are already computed.
met::CdfResult cdf(const VeccTilting& s, int n_samples);

// From the limits and the covariance matrix. tilt = true gives VMET and tilt =
// false gives VSOV. VSOV is also used if the tilting solver does not converge.
met::CdfResult cdf(const arma::vec& a, const arma::vec& b,
                   const arma::mat& Sigma, int m_nn, bool tilt, int n_samples,
                   ReorderMethod reorder_method = ReorderMethod::VECCHIA);

}  // namespace vecc
}  // namespace veccprobit

#endif  // VECCPROBIT_VECC_CDF_H
