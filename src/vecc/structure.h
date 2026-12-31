#ifndef VECCPROBIT_VECC_STRUCTURE_H
#define VECCPROBIT_VECC_STRUCTURE_H

// The ordering of the variables and the conditioning sets.
//
// They determine the covariance matrix implied by the Vecchia approximation,
// and so the probability that the estimator targets. Values that are compared
// with each other, such as those over a grid of parameters, should use the
// same ones.

#include <RcppArmadillo.h>
#include "vecchia.h"

namespace veccprobit {
namespace vecc {

struct VeccStructure {
  arma::uvec   perm;    // perm(k) = original index at position k
  NeighborSets nn;      // conditioning sets, in the new order
  bool         valid = false;
};

}  // namespace vecc
}  // namespace veccprobit

#endif  // VECCPROBIT_VECC_STRUCTURE_H
