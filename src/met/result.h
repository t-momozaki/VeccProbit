#ifndef VECCPROBIT_MET_RESULT_H
#define VECCPROBIT_MET_RESULT_H

// The estimate of a multivariate normal probability.

namespace veccprobit {
namespace met {

struct CdfResult {
  double log_prob;   // log P(a < X < b); -Inf if the probability is 0 or not computed
  double rel_err;    // relative Monte Carlo standard error; 0 if log_prob is -Inf
  bool   ok;         // false if the probability could not be computed
};

}  // namespace met
}  // namespace veccprobit

#endif  // VECCPROBIT_MET_RESULT_H
