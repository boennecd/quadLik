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
    if(shift == 0.) return;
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
      double maximum = -std::numeric_limits<double>::infinity();
      double score_shift = maximum;
      bool extreme_scores = false;
      auto const p = *layout == likelihood_outputs::value_gradient_hessian ?
        likelihood_detail::parameter_count(width, *layout) : 0;
      for(size_t k = 0; k < n; ++k) {
        if(weights[k] == 0) out[k] = -std::numeric_limits<double>::infinity();
        if(std::isnan(out[k]) || out[k] == std::numeric_limits<double>::infinity())
          throw std::domain_error("Invalid conditional log likelihood");
        maximum = std::max(maximum, out[k]);
        // Leave room for s*s' in this batch even if a later batch has much
        // larger likelihoods. Check the scores here instead of on conversion.
        for(size_t j = 1; j <= p; ++j) {
          double const s = std::abs(out[k+j*n]);
          if(s > 1e150 && std::isfinite(s)) {
            score_shift = std::max(score_shift, out[k] + 2*std::log(s) - 700.);
            extreme_scores = true;
          } else if(s != 0. && s < 1e-150) extreme_scores = true;
        }
      }
      if(!std::isfinite(maximum)) {
        // A zero batch still occupies rows in the saved point matrix.
        if constexpr(!std::is_same_v<Writer, std::nullptr_t>) {
          std::fill_n(out, n*width, 0.);
          writer->record(n, out, weights);
        }
        return;
      }
      // For raw outputs keep zero as the common shift whenever possible.
      // Dividing by a very large or small likelihood can lose a finite Hessian.
      if(!result.log_scale) {
        double const limit = std::log(std::numeric_limits<double>::max());
        maximum -= std::clamp(maximum, -limit, limit);
      }
      maximum = std::max(maximum, score_shift);
      if(maximum > shift) {
        if(std::isfinite(shift)) restore_scale(result.values, width, shift - maximum);
        shift = maximum;
      }
      if constexpr(!std::is_same_v<Writer, std::nullptr_t>)
        if(shift != 0.) writer->record_log(n, out, weights, *layout);
      likelihood_detail::exponentiate(out, n, width, *layout, shift, extreme_scores);
    }

    if constexpr(!std::is_same_v<Writer, std::nullptr_t>)
      if(!layout || shift == 0.) writer->record(n, out, weights);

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
