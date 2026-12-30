// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_ACCUMULATE_BATCH_H
#define QUADLIK_DETAIL_ACCUMULATE_BATCH_H

#include "../quadrature.h"
#include <armadillo>
#include <type_traits>

namespace quadLik::detail {

template<class Writer = std::nullptr_t>
inline void accumulate_batch(double *res, size_t n_res, double *outs,
                             size_t n_points, double const *points, double const *weights,
                             integrand const &problem, simple_mem_stack<double> &mem,
                             Writer writer = nullptr) {
  {
    simple_mem_stack<double>::scope callback_memory(mem);
    if constexpr(std::is_same_v<Writer, std::nullptr_t>)
      problem.eval(points, n_points, outs, mem);
    else
      writer->eval(points, n_points, outs, mem, weights);
  }

  char const trans{'T'};
  int const i_n_points = n_points, i_n_res = n_res, incxy{1};
  double const alpha{1};

  arma::blas::gemv
    (&trans, &i_n_points, &i_n_res, &alpha, outs, &i_n_points, weights,
     &incxy, &alpha, res, &incxy);
}

} // namespace quadLik::detail

#endif
