// Overload of reorder.h for a stored covariance matrix.

#include "reorder.h"
#include "oracle.h"

namespace veccprobit {
namespace vecc {

arma::uvec reorder(const arma::mat& Sigma, const arma::vec& a,
                   const arma::vec& b, int m_nn, ReorderMethod method) {
  return reorder(DenseCov(Sigma), a, b, m_nn, method);
}

}  // namespace vecc
}  // namespace veccprobit
