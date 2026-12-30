// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_ACCUMULATE_BATCH_H
#define QUADLIK_DETAIL_ACCUMULATE_BATCH_H

#include "../quadrature.h"
#include <armadillo>
#include <type_traits>

namespace quadLik::detail {

// One accumulator per integration, including all tensor or sparse batches.
// Signed rule weights enter only the final matrix-vector product.
class batch_accumulator {
  likelihood_detail::rule_output result;
  integrand const &problem;
  size_t const width;
  double shift = -std::numeric_limits<double>::infinity();

  // For log_likelihood(), use the running maximum of the log values.
  // When it rises, put every previous sum on the new scale.
  double batch_shift(double *out, size_t n, double const *weights) {
    double maximum = shift;
    for(size_t k = 0; k < n; ++k) {
      if(weights[k] == 0.) out[k] = -std::numeric_limits<double>::infinity();
      if(std::isnan(out[k]) || out[k] == std::numeric_limits<double>::infinity())
        throw std::domain_error("Invalid conditional log likelihood");
      maximum = std::max(maximum, out[k]);
    }
    // integrate() uses raw values. An initial all-zero batch needs no shift.
    if(!result.log_scale || !std::isfinite(maximum)) return 0.;
    if(maximum > shift) {
      double const scale = std::exp(shift - maximum);
      for(size_t j = 0; j < width; ++j) result.values[j] *= scale;
      shift = maximum;
    }
    return shift;
  }

public:
  batch_accumulator(likelihood_detail::rule_output result, integrand const &problem)
    : result(result), problem(problem), width(problem.n_out()) {
    std::fill_n(result.values, width, 0.);
  }

  template<class Writer = std::nullptr_t>
  void add(double * __restrict__ out, size_t n, double const *points, double const *weights,
           simple_mem_stack<double> &mem, Writer writer = nullptr) {
    auto const layout = problem.log_layout();
    {
      simple_mem_stack<double>::scope callback(mem);
      if constexpr(std::is_same_v<Writer, std::nullptr_t>)
        problem.eval_batch(points, n, out, mem);
      else
        writer->eval_batch(points, n, out, mem);
    }

    double const offset = layout ? batch_shift(out, n, weights) : 0.;
    if constexpr(!std::is_same_v<Writer, std::nullptr_t>)
      if(offset != 0.) writer->record_log(n, out, weights, *layout);
    if(layout) likelihood_detail::exponentiate(out, n, width, *layout, offset);
    if constexpr(!std::is_same_v<Writer, std::nullptr_t>)
      if(offset == 0.) writer->record(n, out, weights);

    constexpr char trans = 'T';
    int const rows = n, cols = width, inc = 1;
    constexpr double one = 1.;
    arma::blas::gemv(&trans, &rows, &cols, &one, out, &rows, weights,
                     &inc, &one, result.values, &inc);
  }

  void finish(simple_mem_stack<double> &mem) const {
    simple_mem_stack<double>::scope callback(mem);
    problem.post_process(result.values, mem);
    if(result.log_scale && std::isfinite(shift)) *result.log_scale = shift;
  }
};

} // namespace quadLik::detail

#endif
