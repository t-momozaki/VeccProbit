#ifndef VECCPROBIT_MET_LATTICE_H
#define VECCPROBIT_MET_LATTICE_H

// Randomized quasi-Monte Carlo points for the separation-of-variables
// estimators (Genz, 1992).
//
// Point i is frac(i z + s), where z_k is the fractional part of the square
// root of the k-th prime (the Richtmyer sequence) and s is a random shift.
// Each coordinate u is then replaced by v = |2u - 1|, and the points with v
// replaced by 1 - v are added as antithetic points. The shifts are computed
// from one seed drawn from R's random number generator, so the points are
// reproducible with set.seed().

#include <cstdint>
#include <cstddef>
#include <vector>

namespace veccprobit {
namespace met {

// A 64-bit seed from two uniform random numbers.
uint64_t make_base_seed(double u0, double u1);

class LatticeQmc {
 public:
  // Compute the vector z for dim dimensions. ok() is false only if dim is 0.
  explicit LatticeQmc(unsigned dim);

  bool     ok()  const { return ok_; }
  unsigned dim() const { return dim_; }

  // Fill X with n points in [0, 1]^dim for randomization b: X[j + i * dim] is
  // coordinate j of point i. n must be even, because half of the points are
  // antithetic; with an odd n the last point would not be set.
  void fill_batch(double* X, unsigned n, uint64_t base_seed, unsigned b) const;

 private:
  unsigned            dim_;
  bool                ok_;
  std::vector<double> z_;
};

}  // namespace met
}  // namespace veccprobit

#endif  // VECCPROBIT_MET_LATTICE_H
