// The points of lattice.h.

#include "lattice.h"

#include <cmath>

namespace veccprobit {
namespace met {

namespace {

// The splitmix64 generator (Steele et al., 2014), used to compute the shifts.
inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// An upper bound on the n-th prime (Rosser and Schoenfeld).
inline std::size_t nth_prime_upper(std::size_t n) {
  if (n < 6) return 15;
  const double dn = static_cast<double>(n);
  const double L  = std::log(dn);
  return static_cast<std::size_t>(dn * (L + std::log(L))) + 1;
}

// The first D primes.
std::vector<uint32_t> first_primes(std::size_t D) {
  std::vector<uint32_t> primes;
  if (D == 0) return primes;
  primes.reserve(D);
  const std::size_t N = nth_prime_upper(D);
  std::vector<char> comp(N + 1, 0);
  for (std::size_t p = 2; p <= N && primes.size() < D; ++p) {
    if (!comp[p]) {
      primes.push_back(static_cast<uint32_t>(p));
      for (std::size_t m = p * p; m <= N; m += p) comp[m] = 1;
    }
  }
  return primes;
}

}  // namespace

LatticeQmc::LatticeQmc(unsigned dim) : dim_(dim), ok_(false) {
  if (dim == 0) return;

  // z depends only on dim, so keep the last one for repeated calls.
  static thread_local unsigned            cache_dim = 0;
  static thread_local std::vector<double> cache_z;
  if (dim == cache_dim) { z_ = cache_z; ok_ = true; return; }

  std::vector<uint32_t> pr = first_primes(dim);
  if (pr.size() < dim) return;
  z_.resize(dim);
  for (unsigned k = 0; k < dim; ++k) {
    const double s = std::sqrt(static_cast<double>(pr[k]));
    z_[k] = s - std::floor(s);
  }
  cache_dim = dim;
  cache_z   = z_;
  ok_ = true;
}

void LatticeQmc::fill_batch(double* X, unsigned n, uint64_t base_seed,
                            unsigned b) const {
  const unsigned half = n >> 1;
  const double TWO_POW_M53 = 1.0 / 9007199254740992.0;  // 2^-53

  for (unsigned j = 0; j < dim_; ++j) {
    const double zj = z_[j];
    // The shift, uniform on [0, 1).
    const uint64_t idx = static_cast<uint64_t>(b) * dim_ + j;
    const uint64_t h   = splitmix64(base_seed + 0x9e3779b97f4a7c15ull * idx);
    double a = static_cast<double>(h >> 11) * TWO_POW_M53;

    for (unsigned i = 0; i < half; ++i) {
      // Here a = frac(i z_j + shift).
      const double u = std::fabs(2.0 * a - 1.0);
      X[j + static_cast<std::size_t>(i) * dim_]        = u;
      X[j + static_cast<std::size_t>(half + i) * dim_] = 1.0 - u;
      a += zj;
      if (a >= 1.0) a -= 1.0;
    }
  }
}

uint64_t make_base_seed(double u0, double u1) {
  const uint64_t hi = static_cast<uint64_t>(u0 * 4294967296.0);
  const uint64_t lo = static_cast<uint64_t>(u1 * 4294967296.0);
  return splitmix64((hi << 32) ^ lo);
}

}  // namespace met
}  // namespace veccprobit
