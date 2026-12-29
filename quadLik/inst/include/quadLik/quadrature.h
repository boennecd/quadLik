// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_QUADRATURE_H
#define QUADLIK_QUADRATURE_H

#include "simple-mem-stack.h"
#include <utility>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <limits>
#include <stdexcept>

namespace quadLik {

inline constexpr size_t default_batch_size = 128;

/// Value, gradient and optional full column-major Hessian.
enum class likelihood_outputs { value_gradient, value_gradient_hessian };

/// Supply g(x) at the points requested by the rule. The rule defines the
/// domain and integration measure. Fixed rules require the dimensions and
/// either eval() or a log layout and eval_log(). Mode derivatives use x.
struct integrand {
protected:
  std::optional<likelihood_outputs> log_outputs;

  /// Opt in to log batches. Wrappers forward the inner model's layout.
  explicit integrand(std::optional<likelihood_outputs> layout) : log_outputs(layout) {}

public:
  integrand() = default;
  std::optional<likelihood_outputs> log_layout() const { return log_outputs; }

  /// Positive likelihoods supply log L, parameter scores and optionally the
  /// log Hessian, in the same column order as eval(). No weights or scaling.
  virtual void eval_log(double const *, size_t, double *, simple_mem_stack<double> &) const {
    throw std::logic_error("Supply eval_log() for a log likelihood");
  }

  /// the number of variables
  virtual size_t n_vars() const = 0;
  /// the number of output
  virtual size_t n_out() const = 0;

  /**
   * n_points x n_vars() points at which to evaluate g is passed in points. The
   * output of evaluating g at each point is then written to n_points x n_out()
   * matrix outs. During quadrature, the caller reclaims batch scratch after eval returns.
   * Callbacks must
   * preserve enclosing workspace marks and leave their own marks balanced.
   */
  virtual void eval
    (double const *points, size_t const n_points, double * __restrict__ outs,
     simple_mem_stack<double> &mem) const;

  /// evaluates log g_i for the element chosen for the adaptive method
  virtual double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const {
    throw std::runtime_error("not implemented");
    return 0;
  }

  /**
   * evaluates log g_i and the gradient for the element chosen for the adaptive
   * method
   */
  virtual double log_integrand_grad
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const {
    throw std::runtime_error("not implemented");
    return 0;
  }

  /// evaluates the Hessian of log g_i
  virtual void log_integrand_hess
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const {
    throw std::runtime_error("not implemented");
  }

  /// Optionally post-process the n_out() results. Log batches share a scale
  /// across columns, so any post-processing must be linear in the results.
  /// Preserve enclosing workspace marks, as in eval().
  virtual void post_process
    (double *res, simple_mem_stack<double> &mem) const { }

  virtual ~integrand() = default;
};

/// A rule defines integrate_rule(out, rule, problem, workspace, ...) in its
/// own namespace. It writes one value per output and calls post_process().
/// The output buffer must be disjoint from the integration inputs. Dispatch
/// restores the caller's workspace on return or exception. A rule that keeps
/// live scratch across a callback must give that callback its own scope.
template<class Rule, class... Options>
inline void integrate(double *out, Rule const &rule, integrand const &problem,
                      simple_mem_stack<double> &workspace, Options&&... options) {
  simple_mem_stack<double>::scope rule_memory(workspace);
  integrate_rule(out, rule, problem, workspace, std::forward<Options>(options)...);
}

template<class Rule, class... Options>
inline std::vector<double> integrate(Rule const &rule, integrand const &problem,
                                     simple_mem_stack<double> &workspace, Options&&... options) {
  std::vector<double> result(problem.n_out());
  quadLik::integrate(result.data(), rule, problem, workspace, std::forward<Options>(options)...);
  return result;
}

namespace likelihood_detail {
inline size_t output_count(size_t p, likelihood_outputs layout) {
  constexpr size_t limit = std::numeric_limits<int>::max();
  if(p >= limit)
    throw std::length_error("Too many likelihood parameters");
  if(layout == likelihood_outputs::value_gradient)
    return 1 + p;
  if(layout != likelihood_outputs::value_gradient_hessian)
    throw std::invalid_argument("Unknown likelihood output layout");
  if(p && p > (limit - 1 - p) / p)
    throw std::length_error("Too many likelihood Hessian entries");
  return 1 + p + p*p;
}

inline size_t parameter_count(size_t outputs, likelihood_outputs layout) {
  if(!outputs || outputs > std::numeric_limits<int>::max())
    throw std::invalid_argument("Invalid likelihood output size");
  size_t const p = layout == likelihood_outputs::value_gradient ?
    outputs - 1 : static_cast<size_t>(std::sqrt(static_cast<double>(outputs - 1)));
  if(output_count(p, layout) != outputs)
    throw std::invalid_argument("Expected a value, gradient and full Hessian");
  return p;
}
// Convert log derivatives in place. Form all second derivatives before
// overwriting the scores. Vanishing tail nodes may have infinite scores.
inline void exponentiate(double *out, size_t n, size_t width,
                         likelihood_outputs layout, double shift = 0.) {
  auto const p = parameter_count(width, layout);
  for(size_t k = 0; k < n; ++k)
    out[k] = std::exp(out[k] - shift);
  if(layout == likelihood_outputs::value_gradient_hessian)
    for(size_t j = 0; j < p; ++j)
      for(size_t i = 0; i < p; ++i) {
        auto h = out + (1+p+i+j*p)*n;
        auto si = out + (1+i)*n, sj = out + (1+j)*n;
        for(size_t k = 0; k < n; ++k)
          h[k] = out[k] == 0 ? 0 : out[k] * (h[k] + si[k]*sj[k]);
      }
  for(size_t j = 1; j <= p; ++j)
    for(size_t k = 0; k < n; ++k)
      out[k+j*n] = out[k] == 0 ? 0 : out[k]*out[k+j*n];
}

// Built-in rules can return a common log scale to log_likelihood(). A
// third-party rule accepting double * still writes ordinary raw integrals.
struct rule_output {
  double *values, *log_scale;
  rule_output(double *values, double *log_scale = nullptr)
    : values(values), log_scale(log_scale) {}
  operator double *() const { return values; }
};
} // namespace likelihood_detail

inline void integrand::eval(double const *points, size_t n, double *out,
                            simple_mem_stack<double> &mem) const {
  if(!log_outputs) throw std::logic_error("Supply eval() or select a log likelihood layout");
  simple_mem_stack<double>::scope callback(mem);
  eval_log(points, n, out, mem);
  likelihood_detail::exponentiate(out, n, n_out(), *log_outputs);
}

namespace integrands {

/// Sum conditional log likelihoods in factor order. Each factor supplies
/// its own parameter block. Map shared parameters after integration.
class likelihood_product final : public integrand {
  std::vector<integrand const *> problems;
  std::vector<size_t> counts;
  size_t v_n_vars = 0, v_n_out = 1, max_width = 0;

public:
  /// The caller owns the factors. Supply log derivatives directly without
  /// post-processing. Value-only factors work with either layout.
  likelihood_product(std::vector<integrand const *> const &problems,
                     likelihood_outputs layout = likelihood_outputs::value_gradient);

  size_t n_vars() const override { return v_n_vars; }
  size_t n_out() const override { return v_n_out; }

  void eval_log(double const *, size_t, double *, simple_mem_stack<double> &) const override;

  double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const;

  double log_integrand_grad
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const;

  void log_integrand_hess
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const;
};

} // namespace integrands
} // namespace quadLik

#include "detail/quadrature-impl.h"

#endif
