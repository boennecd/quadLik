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

  static void restore_scale(double *res, size_t n, double shift) {
    // Raw integrals can be representable even when exp(shift) is not.
    double const factor = std::exp(shift);
    for(size_t j = 0; j < n; ++j)
      if(std::isnormal(factor)) res[j] *= factor;
      else if(res[j] != 0.)
        res[j] = std::copysign(std::exp(std::log(std::abs(res[j])) + shift), res[j]);
  }

public:
  batch_accumulator(likelihood_detail::rule_output result, integrand const &problem)
    : result(result), problem(problem), width(problem.n_out()) {
    std::fill_n(result.values, width, 0.);
  }

  template<class Writer = std::nullptr_t>
  void add(double *out, size_t n, double const *points, double const *weights,
           simple_mem_stack<double> &mem, Writer writer = nullptr) {
    auto const layout = problem.log_layout();
    {
      simple_mem_stack<double>::scope callback(mem);
      if constexpr(std::is_same_v<Writer, std::nullptr_t>)
        problem.eval_batch(points, n, out, mem);
      else
        writer->eval_batch(points, n, out, mem);
    }

    if(layout) {
      double maximum = shift;
      for(size_t k = 0; k < n; ++k) {
        if(weights[k] == 0) out[k] = -std::numeric_limits<double>::infinity();
        if(std::isnan(out[k]) || out[k] == std::numeric_limits<double>::infinity())
          throw std::domain_error("Invalid conditional log likelihood");
        maximum = std::max(maximum, out[k]);
      }
      if(!std::isfinite(maximum)) {
        // A zero batch still occupies rows in the saved point matrix.
        if constexpr(!std::is_same_v<Writer, std::nullptr_t>) {
          std::fill_n(out, n*width, 0.);
          writer->record(n, out, weights);
        }
        return;
      }
      if(maximum > shift) {
        if(std::isfinite(shift)) {
          double const factor = std::exp(shift - maximum);
          for(size_t j = 0; j < width; ++j) result.values[j] *= factor;
        }
        shift = maximum;
      }
      likelihood_detail::exponentiate(out, n, width, *layout, shift);
    }

    if constexpr(!std::is_same_v<Writer, std::nullptr_t>) {
      // Save raw contributions now, even if a later batch raises the shift.
      auto values = writer->record(n, out, weights);
      if(layout) restore_scale(values, n, shift);
    }

    constexpr char trans = 'T';
    int const rows = n, cols = width, inc = 1;
    constexpr double one = 1.;
    arma::blas::gemv(&trans, &rows, &cols, &one, out, &rows, weights,
                     &inc, &one, result.values, &inc);
  }

  void finish(simple_mem_stack<double> &mem) const {
    auto res = result.values;
    simple_mem_stack<double>::scope callback(mem);
    problem.post_process(res, mem);
    if(!problem.log_layout() || !std::isfinite(shift)) return;
    if(result.log_scale) {
      *result.log_scale = shift;
      return;
    }
    restore_scale(res, width, shift);
  }
};

} // namespace quadLik::detail

#endif
