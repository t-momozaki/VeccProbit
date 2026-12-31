#ifndef VECCPROBIT_VECC_KDTREE_H
#define VECCPROBIT_VECC_KDTREE_H

// A kd-tree (Bentley, 1975) for nearest-neighbor search among the locations
// placed earlier in the ordering. It is used to find the conditioning sets for
// the kernels of this package (neighbor_sets() in vecchia.h).

#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace veccprobit {
namespace vecc {

class KdTree {
 public:
  // Build the tree for n points in d dimensions in O(n log n) time. coord(i,
  // k) returns coordinate k of point i.
  KdTree(std::function<double(arma::uword, arma::uword)> coord, arma::uword n,
         arma::uword d)
      : n_(n), d_(d), coords_(static_cast<std::size_t>(n) * d), root_(NONE) {
    for (arma::uword i = 0; i < n_; ++i)
      for (arma::uword k = 0; k < d_; ++k)
        coords_[static_cast<std::size_t>(i) * d_ + k] = coord(i, k);

    if (n_ == 0 || d_ == 0) return;
    std::vector<arma::uword> ids(n_);
    for (arma::uword i = 0; i < n_; ++i) ids[i] = i;
    nodes_.reserve(n_);
    root_ = build(ids, 0, n_, 0);
  }

  // The k points nearest to query among those with index less than max_id, in
  // ascending order of distance. Ties go to the smaller index. Fewer than k
  // are returned if max_id < k.
  void ordered_knn(const double* query, arma::uword k, arma::uword max_id,
                   std::vector<arma::uword>& out) const {
    out.clear();
    if (k == 0 || root_ == NONE) return;

    // The best k points so far, as a heap with the farthest at the front.
    std::vector<std::pair<double, arma::uword> > heap;
    heap.reserve(k);
    knn_recurse(root_, query, k, max_id, heap);

    std::sort(heap.begin(), heap.end(), worse_than);
    out.resize(heap.size());
    for (std::size_t t = 0; t < heap.size(); ++t) out[t] = heap[t].second;
  }

 private:
  static const arma::uword NONE = std::numeric_limits<arma::uword>::max();

  struct Node {
    arma::uword point;   // index of the point at this node
    arma::uword axis;    // splitting axis
    arma::uword left;    // index of the child node, or NONE
    arma::uword right;
  };

  arma::uword                 n_, d_;
  std::vector<double>         coords_;   // coords_[i * d + k] is coordinate k of point i
  std::vector<Node>           nodes_;
  arma::uword                 root_;

  const double* pt(arma::uword id) const {
    return &coords_[static_cast<std::size_t>(id) * d_];
  }

  double dist2(const double* q, arma::uword id) const {
    const double* p = pt(id);
    double s = 0.0;
    for (arma::uword k = 0; k < d_; ++k) {
      const double diff = q[k] - p[k];
      s += diff * diff;
    }
    return s;
  }

  // True if a is nearer than b. Ties go to the smaller index.
  static bool worse_than(const std::pair<double, arma::uword>& a,
                         const std::pair<double, arma::uword>& b) {
    if (a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  }

  // Split at the median, cycling through the axes. Nodes are referred to by
  // index because nodes_ grows during the recursion.
  arma::uword build(std::vector<arma::uword>& ids, arma::uword lo,
                    arma::uword hi, arma::uword depth) {
    if (lo >= hi) return NONE;
    const arma::uword axis = depth % d_;
    const arma::uword mid  = lo + (hi - lo) / 2;
    std::nth_element(ids.begin() + lo, ids.begin() + mid, ids.begin() + hi,
                     [&](arma::uword a, arma::uword b) {
                       return coords_[static_cast<std::size_t>(a) * d_ + axis] <
                              coords_[static_cast<std::size_t>(b) * d_ + axis];
                     });
    const arma::uword node = nodes_.size();
    nodes_.push_back(Node());
    const arma::uword pid = ids[mid];
    const arma::uword l   = build(ids, lo, mid, depth + 1);
    const arma::uword r   = build(ids, mid + 1, hi, depth + 1);
    nodes_[node].point = pid;
    nodes_[node].axis  = axis;
    nodes_[node].left  = l;
    nodes_[node].right = r;
    return node;
  }

  void knn_recurse(arma::uword node, const double* q, arma::uword k,
                   arma::uword max_id,
                   std::vector<std::pair<double, arma::uword> >& heap) const {
    if (node == NONE) return;
    const Node& nd = nodes_[node];

    if (nd.point < max_id) {
      const double d2 = dist2(q, nd.point);
      const std::pair<double, arma::uword> cand(d2, nd.point);
      if (heap.size() < k) {
        heap.push_back(cand);
        std::push_heap(heap.begin(), heap.end(), worse_than);
      } else if (worse_than(cand, heap.front())) {
        std::pop_heap(heap.begin(), heap.end(), worse_than);
        heap.back() = cand;
        std::push_heap(heap.begin(), heap.end(), worse_than);
      }
    }

    const double diff = q[nd.axis] - coords_[static_cast<std::size_t>(nd.point) *
                                                 d_ + nd.axis];
    // near and far are macros in <windows.h>.
    const arma::uword near_child = (diff < 0.0) ? nd.left : nd.right;
    const arma::uword far_child  = (diff < 0.0) ? nd.right : nd.left;

    knn_recurse(near_child, q, k, max_id, heap);

    // Points on the other side of the splitting plane are at least |diff|
    // away.
    if (heap.size() < k || diff * diff <= heap.front().first)
      knn_recurse(far_child, q, k, max_id, heap);
  }
};

}  // namespace vecc
}  // namespace veccprobit

#endif  // VECCPROBIT_VECC_KDTREE_H
