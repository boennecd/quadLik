// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_QUADRATURE_H
#define QUADLIK_QUADRATURE_H

#include "simple-mem-stack.h"
#include <array>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <stdexcept>

namespace quadLik {

inline constexpr size_t default_batch_size = 128;

/// Supply g(x) at the points requested by the rule. The rule defines the
/// domain and integration measure. Fixed rules only require eval() and the
/// dimensions. Adaptation can also use derivatives of log g(x).
struct integrand {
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
     simple_mem_stack<double> &mem) const = 0;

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

  /// Optionally post-process the n_out() results. Preserve enclosing workspace
  /// marks, as in eval().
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

/// Raw conditional likelihood, gradient and optional full column-major Hessian.
enum class likelihood_outputs { value_gradient, value_gradient_hessian };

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

// A conversion to a temporary factor would leave a dangling reference.
inline integrand const &as_integrand(integrand const &value) { return value; }
inline integrand const &as_integrand(integrand const &&) = delete;

// Visit the current members in parameter order. No addresses survive a move.
template<class... Factors>
struct factor_list {
  std::tuple<Factors...> values;
  std::array<size_t, sizeof...(Factors)> widths;

  template<class... Args>
  explicit factor_list(Args&&... factors): values(std::forward<Args>(factors)...) {}

  template<class Visit>
  void each(Visit visit) const {
    std::apply([&](auto const &...factor) { (visit(as_integrand(factor)), ...); }, values);
  }
};

// std::vector declares a copy constructor even for move-only elements.
// Propagate the element constraint so an outer vector can move the model.
template<bool Copyable>
struct factor_copy {};

template<>
struct factor_copy<false> {
  factor_copy() = default;
  factor_copy(factor_copy const &) = delete;
  factor_copy(factor_copy &&) = default;
};

template<class T>
struct factor_list<std::vector<T>> : factor_copy<std::is_copy_constructible_v<T>> {
  std::vector<T> values;
  std::vector<size_t> widths;

  explicit factor_list(std::vector<T> factors):
    values(std::move(factors)), widths(values.size()) {}

  template<class Factor>
  static integrand const &get(Factor const &value) { return as_integrand(value); }

  template<class Factor>
  static integrand const &get(std::unique_ptr<Factor> const &value) {
    if(!value) throw std::invalid_argument("Null likelihood factor");
    return as_integrand(*value);
  }

  template<class Visit>
  void each(Visit visit) const {
    for(auto const &factor : values) visit(get(factor));
  }
};

} // namespace likelihood_detail

namespace integrands {

/**
 * Multiply the first output of each factor. Both derivative layouts
 * use the product rule without division, including at a zero factor.
 * Each factor contributes one parameter block in input order. For
 * parameter j of factor i, return its derivative times the product of
 * all other factors. The full Hessian also includes mixed blocks.
 *
 * Pass concrete factors separately for inline storage or pass a vector of
 * values or unique pointers. Copy lvalues, move rvalues and borrow only
 * with std::cref. Borrowed objects must outlive the product and its copies.
 * Supply raw Hessian blocks in eval(). Map shared parameters after integration.
 */
template<class... Factors>
class likelihood_product final : public integrand {
  // A forwarding factory can explicitly supply reference types.
  likelihood_detail::factor_list<std::decay_t<Factors>...> factors;
  size_t v_n_vars = 0, v_n_out = 1;
  bool hessian;

  template<bool Hessian>
  void eval_product(double const *points, size_t n, double *out,
                    simple_mem_stack<double> &mem) const;

public:
  explicit likelihood_product(Factors... values):
    likelihood_product(likelihood_outputs::value_gradient, std::forward<Factors>(values)...) {}
  likelihood_product(likelihood_outputs layout, Factors... values);

  size_t n_vars() const { return v_n_vars; }
  size_t n_out() const { return v_n_out; }

  void eval
    (double const *points, size_t const n_points, double * __restrict__ outs,
     simple_mem_stack<double> &mem) const;

  double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const;

  double log_integrand_grad
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const;

  void log_integrand_hess
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const;

  void post_process(double *res, simple_mem_stack<double> &mem) const;
};

} // namespace integrands
} // namespace quadLik

#include "detail/quadrature-impl.h"

#endif
