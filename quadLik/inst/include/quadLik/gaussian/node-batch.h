// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_NODE_BATCH_H
#define QUADLIK_GAUSSIAN_NODE_BATCH_H

#include <cstddef>

namespace quadLik::gaussian {

/// A borrowed view of standard-normal nodes and their rule weights.
/// Row i has weight weights[i] and coordinate j at points[i + j*n_points].
/// Use the actual row count, including in a short final batch. The weights
/// include the normal measure and can be negative for a sparse grid.
///
/// The pointers are valid only during the callback. Copy any data you keep.
/// On repeated passes with the same rule, dimension and batch size, offset + i
/// identifies the same point in the order used by integrate() (starting at 0).
struct node_batch {
  double const *points;
  double const *weights;
  std::size_t n_points;
  std::size_t n_vars;
  std::size_t offset;
};

} // namespace quadLik::gaussian

#endif
