// Overloads of vecchia.h for a stored covariance matrix.

#include "vecchia.h"
#include "oracle.h"

namespace veccprobit {
namespace vecc {

NeighborSets find_nn_corr(const arma::mat& Sigma, int m_nn) {
  return find_nn_corr(DenseCov(Sigma), m_nn);
}

VecchiaFactor vecchia_factor(const arma::mat& Sigma, const NeighborSets& nn) {
  return vecchia_factor(DenseCov(Sigma), nn);
}

}  // namespace vecc
}  // namespace veccprobit
