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
#include <optional>
#include <limits>
#include <stdexcept>

namespace quadLik {

inline constexpr size_t default_batch_size = 128;

/// With n_out() == 1, either layout gives the value alone.
/// Otherwise include the gradient and, if requested, the full column-major Hessian.
enum class likelihood_outputs { value_gradient, value_gradient_hessian };

/// Supply g(x) at the points requested by the rule. The rule defines the
/// domain and integration measure. Fixed rules require the dimensions and
/// either eval() or a log layout and eval_log(). Mode derivatives use x.
/// For direct calls to these callbacks, keep output buffers disjoint from
/// the input points, model data and each other. The built-in rules do this
/// for you. Access each output only through its supplied pointer or a view
/// derived from it during the call.
struct integrand {
protected:
  std::optional<likelihood_outputs> log_outputs;

  /// Opt in to log batches. Wrappers forward the inner model's layout.
  explicit integrand(std::optional<likelihood_outputs> layout) : log_outputs(layout) {}

public:
  integrand() = default;
  std::optional<likelihood_outputs> log_layout() const { return log_outputs; }

  /// Supply log L alone, log L and the parameter score, or both and the
  /// full parameter Hessian of log L. Omit weights and scaling.
  virtual void eval_log(double const *, size_t, double * __restrict__,
                        simple_mem_stack<double> &) const {
    throw std::logic_error("Supply eval_log() for a log likelihood");
  }

  /// the number of variables
  virtual size_t n_vars() const = 0;
  /// Number of output columns per point.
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

  /// Return log g_i at one point for adaptive quadrature.
  virtual double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const {
    throw std::runtime_error("not implemented");
    return 0;
  }

  /// Return log g_i and write its gradient with respect to the integration
  /// variables to grad. Hold the model parameters fixed.
  virtual double log_integrand_grad_wrt_point
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const {
    throw std::runtime_error("Log integrand gradient is unavailable");
  }

  /// Write the Hessian of log g_i with respect to the integration variables to hess.
  virtual void log_integrand_hess_wrt_point
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const {
    throw std::runtime_error("Log integrand Hessian is unavailable");
  }

  /// Optionally post-process the n_out() results. Log batches share a scale
  /// across columns, so any post-processing must be linear in the results.
  /// Preserve enclosing workspace marks, as in eval().
  virtual void post_process
    (double *res, simple_mem_stack<double> &mem) const { }

  virtual ~integrand() = default;

  /// Evaluate on the scale selected by the constructor.
  void eval_batch(double const *points, size_t n, double *out, simple_mem_stack<double> &mem) const {
    if(log_outputs) eval_log(points, n, out, mem);
    else eval(points, n, out, mem);
  }

  /// Evaluate on the selected scale and copy the model coordinates to a column-major
  /// buffer with leading dimension stride. Coordinate transformations must
  /// preserve n_vars() and forward the transformed points to the inner model.
  virtual void eval_with_points(double const *points, size_t n, double *out,
                                simple_mem_stack<double> &mem,
                                double *saved, size_t stride) const {
    size_t const dim = n_vars();
    for(size_t j = 0; j < dim; ++j)
      std::copy_n(points + j*n, n, saved + j*stride);
    eval_batch(points, n, out, mem);
  }
};

/// Number of rows to allocate for save_contributions(). A rule supplies
/// rule_point_count(rule, dimension) in its own namespace.
template<class Rule>
inline size_t n_points(Rule const &rule, size_t dimension) {
  if(!dimension)
    throw std::invalid_argument("Supply a positive dimension");
  size_t const n = rule_point_count(rule, dimension);
  if(!n || n > std::vector<double>().max_size() / dimension)
    throw std::length_error("The point matrix exceeds supported dimensions");
  return n;
}

/// Save the model points and the signed contributions to one zero-based
/// output column before post_process(). For N = n_points(rule, dimension),
/// supply N * dimension doubles in column-major order and N contributions.
/// Keep both buffers disjoint from each other, the inputs and the result.
struct save_contributions {
  size_t column;
  double *points;
  size_t points_size;
  double *values;
  size_t values_size;

  save_contributions(size_t column, double *points, size_t points_size,
                     double *values, size_t values_size)
    : column(column), points(points), points_size(points_size),
      values(values), values_size(values_size) {}

  save_contributions(size_t column, std::vector<double> &points, std::vector<double> &values)
    : save_contributions(column, points.data(), points.size(), values.data(), values.size()) {}
};

namespace detail { class batch_accumulator; }

/// A custom rule can accept a contribution_writer& after the workspace.
/// Use eval() in place of problem.eval() with the weights for these rows.
/// Accumulate the outputs and call post_process() as for ordinary integration.
class contribution_writer {
  integrand const &problem;
  save_contributions const save;
  size_t const rows;
  size_t offset = 0;

public:
  contribution_writer(integrand const &problem, size_t rows, save_contributions save, double *out)
    : problem(problem), save(save), rows(rows) {
    if(save.column >= problem.n_out())
      throw std::invalid_argument("Invalid contribution column");
    if(!out || !rows || !save.points || !save.values || save.values_size < rows ||
       save.points_size / rows < problem.n_vars())
      throw std::invalid_argument("Supply space for the result, points and contributions");
    auto overlap = [](double *x, size_t nx, double *y, size_t ny) {
      std::less<double *> before;
      return before(x, y + ny) && before(y, x + nx);
    };
    size_t const coordinates = rows * problem.n_vars();
    if(overlap(save.points, coordinates, save.values, rows) ||
       overlap(out, problem.n_out(), save.points, coordinates) ||
       overlap(out, problem.n_out(), save.values, rows))
      throw std::invalid_argument("Output buffers overlap");
  }

  void eval(double const *points, size_t n, double *out,
            simple_mem_stack<double> &mem, double const *weights);

private:
  friend class detail::batch_accumulator;

  void eval_batch(double const *points, size_t n, double *out,
                  simple_mem_stack<double> &mem) {
    if(n > rows - offset)
      throw std::length_error("Rule supplied too many points");
    problem.eval_with_points(points, n, out, mem, save.points + offset, rows);
  }

  void record_log(size_t n, double const *out, double const *weights,
                  likelihood_outputs layout);

  void record(size_t n, double const *out, double const *weights) {
    auto const column = out + save.column * n;
    auto values = save.values + offset;
    for(size_t i = 0; i < n; ++i)
      values[i] = weights[i] * column[i];
    offset += n;
  }

public:
  void finish() const {
    if(offset != rows)
      throw std::length_error("Rule supplied too few points");
  }
};

namespace likelihood_detail {
/// Pass the same options through for raw and log results. Only the saving
/// overload needs a point count and a writer for the duration of the rule.
template<class Output, class Rule, class... Options>
inline void dispatch(Output out, Rule const &rule, integrand const &problem,
                     simple_mem_stack<double> &workspace, save_contributions save,
                     Options&&... options) {
  simple_mem_stack<double>::scope rule_memory(workspace);
  contribution_writer writer(problem, n_points(rule, problem.n_vars()), save, out);
  integrate_rule(out, rule, problem, workspace, writer, std::forward<Options>(options)...);
  writer.finish();
}

template<class Output, class Rule, class... Options>
inline void dispatch(Output out, Rule const &rule, integrand const &problem,
                     simple_mem_stack<double> &workspace, Options&&... options) {
  simple_mem_stack<double>::scope rule_memory(workspace);
  integrate_rule(out, rule, problem, workspace, std::forward<Options>(options)...);
}
} // namespace likelihood_detail

/// A rule defines integrate_rule(out, rule, problem, workspace, ...) in its
/// own namespace. It writes one value per output and calls post_process().
/// The output buffer must be disjoint from the integration inputs. Dispatch
/// restores the caller's workspace on return or exception. A rule that keeps
/// live scratch across a callback must give that callback its own scope.
template<class Rule, class... Options>
inline void integrate(double *out, Rule const &rule, integrand const &problem,
                      simple_mem_stack<double> &workspace, Options&&... options) {
  likelihood_detail::dispatch(out, rule, problem, workspace, std::forward<Options>(options)...);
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

// Convert log f, score s and log Hessian H to v, v*s and v*(H + s*s').
// The accumulator tracks the shift across batches. Direct evaluation
// uses the default shift of zero to return raw values and derivatives.
// Keep the scores intact until all Hessian entries have been formed.
// The score products and scaled contributions must fit in a double.
inline void exponentiate(double *out, size_t n, size_t width,
                         likelihood_outputs layout, double shift = 0.) {
  size_t const p = parameter_count(width, layout);
  for(size_t k = 0; k < n; ++k) {
    out[k] = std::exp(out[k] - shift);
    if(out[k] == 0.) // Ignore undefined scores at nodes with zero mass.
      for(size_t j = 1; j < width; ++j) out[k+j*n] = 0.;
  }
  if(layout == likelihood_outputs::value_gradient_hessian)
    for(size_t j = 0; j < p; ++j)
      for(size_t i = 0; i < p; ++i) {
        auto h = out + (1+p+i+j*p)*n;
        auto si = out + (1+i)*n, sj = out + (1+j)*n;
        for(size_t k = 0; k < n; ++k)
          h[k] = out[k]*(h[k] + si[k]*sj[k]);
      }
  for(size_t j = 1; j <= p; ++j)
    for(size_t k = 0; k < n; ++k)
      out[k+j*n] *= out[k];
}

// Only rules that support a common log scale receive rule_output.
// Keep double* for custom rules, including templates that deduce T from T*.
template<class Rule> inline constexpr bool returns_log_scale = false;

struct rule_output {
  double *values, *log_scale;
  rule_output(double *values, double *log_scale = nullptr)
    : values(values), log_scale(log_scale) {}
  operator double *() const { return values; }
};
} // namespace likelihood_detail

// A raw mass can fit even when it would round to zero on the scale of
// the integral. Save only the requested column before changing the scale.
inline void contribution_writer::record_log(size_t n, double const *out, double const *weights,
                                            likelihood_outputs layout) {
  size_t const p = likelihood_detail::parameter_count(problem.n_out(), layout);
  size_t const column = save.column;
  for(size_t k = 0; k < n; ++k) {
    double &value = save.values[offset + k];
    double const v = std::exp(out[k]);
    if(v == 0.) {
      value = 0.;
      continue;
    }
    value = column ? out[k+n*column] : 1.;
    if(column > p) {
      auto const index = column - 1 - p;
      value += out[k+n*(1+index%p)] * out[k+n*(1+index/p)];
    }
    value = weights[k] * (v * value);
  }
  offset += n;
}

inline void contribution_writer::eval(double const *points, size_t n, double *out,
                                      simple_mem_stack<double> &mem, double const *weights) {
  eval_batch(points, n, out, mem);
  if(auto layout = problem.log_layout())
    likelihood_detail::exponentiate(out, n, problem.n_out(), *layout);
  record(n, out, weights);
}

inline void integrand::eval(double const *points, size_t n, double * __restrict__ out,
                            simple_mem_stack<double> &mem) const {
  if(!log_outputs) throw std::logic_error("Supply eval() or select a log likelihood layout");
  simple_mem_stack<double>::scope callback(mem);
  eval_log(points, n, out, mem);
  likelihood_detail::exponentiate(out, n, n_out(), *log_outputs);
}

namespace likelihood_detail {
// A conversion to a temporary factor would leave a dangling reference.
inline integrand const &as_integrand(integrand const &value) { return value; }
inline integrand const &as_integrand(integrand const &&) = delete;

// Visit the current members in parameter order. No addresses survive a move.
template<class... Factors>
struct factor_list {
  // When moving the tuple, copy a factor that explicitly deletes its move
  // constructor. A const rvalue selects its copy constructor instead.
  std::tuple<std::conditional_t<std::is_move_constructible_v<Factors>,
                                Factors, Factors const>...> values;
  std::array<size_t, sizeof...(Factors)> counts;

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
  factor_copy &operator=(factor_copy &&) = default;
};

template<class T>
struct factor_list<std::vector<T>> : factor_copy<std::is_copy_constructible_v<T>> {
  std::vector<T> values;
  std::vector<size_t> counts;

  explicit factor_list(std::vector<T> factors):
    values(std::move(factors)), counts(values.size()) {}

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

/// Sum conditional log likelihoods in factor order. Each factor supplies
/// its own parameter block. Map shared parameters after integration.
/// Pass concrete factors separately for inline storage or pass a vector of
/// values or unique pointers. Copy lvalues, move rvalues and borrow with
/// std::cref. Borrowed objects must outlive the product and its copies.
/// Supply log Hessians directly. The gradient layout also supports linear
/// post-processing. Value-only factors work with either layout.
template<class... Factors>
class likelihood_product final : public integrand {
  // A forwarding factory can explicitly supply reference types.
  likelihood_detail::factor_list<std::decay_t<Factors>...> factors;
  size_t v_n_vars = 0, v_n_out = 1, max_width = 0;

public:
  // Forward straight into storage. Leave copying the product itself to
  // its copy constructor, including for a product with just one factor.
  template<class... Args, std::enable_if_t<sizeof...(Args) == sizeof...(Factors) &&
    (!std::is_same_v<likelihood_product, std::decay_t<Args>> && ...), int> = 0>
  explicit likelihood_product(Args&&... values):
    likelihood_product(likelihood_outputs::value_gradient, std::forward<Args>(values)...) {}

  template<class... Args>
  likelihood_product(likelihood_outputs layout, Args&&... values);

  size_t n_vars() const override { return v_n_vars; }
  size_t n_out() const override { return v_n_out; }

  void eval_log(double const *, size_t, double * __restrict__,
                simple_mem_stack<double> &) const override;

  void post_process(double *, simple_mem_stack<double> &) const override;

  double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const override;

  double log_integrand_grad_wrt_point
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const override;

  void log_integrand_hess_wrt_point
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const override;
};

template<class... Factors>
likelihood_product(Factors...) -> likelihood_product<Factors...>;

template<class... Factors>
likelihood_product(likelihood_outputs, Factors...) -> likelihood_product<Factors...>;

} // namespace integrands
} // namespace quadLik

#include "detail/quadrature-impl.h"

#endif
