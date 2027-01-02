// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_TRANSFORM_H
#define QUADLIK_GAUSSIAN_TRANSFORM_H

#include "../quadrature.h"
#include <armadillo>
#include <type_traits>
#include <utility>
#include "../detail/blas.h"
#include <psqn-bfgs.h>

namespace quadLik::gaussian {

/// The mode search borrows the model and workspace for its duration.
class mode_problem final : public PSQN::problem {
  integrand const &problem;
  simple_mem_stack<double> &mem;
  PSQN::psqn_uint const v_n_vars = problem.n_vars();

public:
  // Require an lvalue before converting a holder to its integrand reference.
  template<class T, std::enable_if_t<std::is_lvalue_reference_v<T>, int> = 0>
  mode_problem(T &&value, simple_mem_stack<double> &mem):
    problem(likelihood_detail::as_integrand(value)), mem(mem) {}

  template<class T>
  mode_problem(std::reference_wrapper<T> value, simple_mem_stack<double> &mem):
    mode_problem(value.get(), mem) {}

  PSQN::psqn_uint size() const { return v_n_vars; }
  double func(double const *val);

  double grad(double const * __restrict__ val,
              double       * __restrict__ gr);
  void hess(double const *val, double *out);
};

/// Settings for the BFGS mode search in adaptive_model and adaptive_transform.
/// Set only the fields you need before constructing the model.
struct adaptive_options {
  double rel_eps = 1e-6;           ///< Relative tolerance for the objective.
  PSQN::psqn_uint max_it = 1000;  ///< Maximum number of iterations.
  double c1 = 1e-4;                ///< Wolfe sufficient decrease threshold.
  double c2 = .9;                  ///< Wolfe curvature threshold.
  double gr_tol = -1;              ///< Gradient norm tolerance. Negative disables the check.
};

enum class adaptation_status { success, optimizer_failure, invalid_curvature };

/**
 * Own the change of variables u = mu + L x for standard normal x.
 * The lower triangular L satisfies L L' = inverse(H), where H is the
 * negative log posterior Hessian at the mode. No integrand, workspace
 * or output count is retained. Share a const transform across workers.
 */
class adaptive_transform {
  arma::vec mu;
  arma::mat L;
  double log_jacobian = 0;
  adaptation_status state = adaptation_status::success;

  bool valid_factor() const;

public:
  /// Fit with BFGS. On failure, use the identity and report the reason.
  adaptive_transform(
    integrand const &problem, simple_mem_stack<double> &mem,
    adaptive_options const &options = {});

  /// Copy a finite mode and lower triangular factor with positive diagonal.
  /// Invalid inputs throw std::invalid_argument. This path does not fit a mode.
  adaptive_transform(arma::vec const &mode, arma::mat const &lower_factor);

  size_t n_vars() const { return mu.n_elem; }
  arma::vec const &mode() const & { return mu; }
  arma::vec mode() const && { return mu; }
  arma::mat const &lower_factor() const & { return L; }
  arma::mat lower_factor() const && { return L; }
  double log_det() const { return log_jacobian; }
  adaptation_status status() const { return state; }

  /// x and u are column-major n by n_vars() matrices with one node per row.
  /// Write log|det L| + (x'x - u'u)/2 per node to log_weights[n].
  /// Supply three disjoint buffers. No quadrature weights are included.
  /// If you call apply() inside a callback, also override eval_with_points()
  /// to save u with the supplied stride. The default saves x first.
  void apply(double const *x, size_t n, double *u, double *log_weights) const;
};

/**
 * Own the model and transform by default. Pass std::cref(model) or
 * std::cref(transform) to borrow either one. Keep borrowed objects alive
 * at stable addresses and leave the transform unchanged through integration.
 * For ordinary batches, multiply every output by the
 * Jacobian and normal density ratio. For log batches, add the log correction
 * only to the log likelihood. The rule scales the outputs together.
 */
template<class Model, class Transform = adaptive_transform>
class adaptive_model final : public integrand {
  std::decay_t<Model> model;
  integrand const &problem() const { return likelihood_detail::as_integrand(model); }
  size_t const v_n_out{problem().n_out()};
  std::decay_t<Transform> mapping;

  template<bool Save>
  void eval_impl(double const *, size_t, double *, simple_mem_stack<double> &,
                 double *, size_t) const;

public:
  template<class T>
  adaptive_model(T &&problem, simple_mem_stack<double> &mem,
                 adaptive_options const &options = {});

  /// Copy, move or explicitly borrow a prepared transform of matching dimension.
  template<class T>
  adaptive_model(T &&problem, Transform map);

  /// Only a live wrapper can lend its transform.
  adaptive_transform const &transform() const & { return mapping; }
  adaptive_transform transform() && { return std::move(mapping); }
  adaptive_transform transform() const && { return mapping; }
  size_t n_vars() const override { return transform().n_vars(); }
  size_t n_out() const override { return v_n_out; }

  void eval(double const *x, size_t n, double * __restrict__ out,
            simple_mem_stack<double> &mem) const override {
    if(log_layout()) return integrand::eval(x, n, out, mem);
    eval_impl<false>(x, n, out, mem, nullptr, 0);
  }
  void eval_log(double const *x, size_t n, double * __restrict__ out,
                simple_mem_stack<double> &mem) const override {
    if(!log_layout()) return integrand::eval_log(x, n, out, mem);
    eval_impl<false>(x, n, out, mem, nullptr, 0);
  }
  void eval_with_points(double const *x, size_t n, double *out,
                        simple_mem_stack<double> &mem,
                        double *saved, size_t stride) const override {
    eval_impl<true>(x, n, out, mem, saved, stride);
  }

  void post_process(double *res, simple_mem_stack<double> &mem) const override;
};

template<class Model>
adaptive_model(Model, simple_mem_stack<double> &, adaptive_options const & = {})
  -> adaptive_model<Model>;

template<class Model>
adaptive_model(Model, adaptive_transform const &) -> adaptive_model<Model>;

template<class Model>
adaptive_model(Model, std::reference_wrapper<adaptive_transform const>)
  -> adaptive_model<Model, std::reference_wrapper<adaptive_transform const>>;

/**
 * Evaluate a conditional model under N(0, Sigma). The two-argument
 * constructor forwards all outputs and post-processing of the inner model.
 * Supply a likelihood layout to append the unique covariance parameters
 * in lower-triangle column order. The inner model supplies log derivatives
 * in eval_log() or ordinary derivatives in eval().
 *
 * For ordinary gradients without a reference, eval() stores weighted second moments.
 * integrate() calls post_process() to convert them to covariance derivatives.
 * The Hessian and fixed-reference paths compute all derivatives at each node.
 *
 * Gaussian wrappers copy lvalues and move rvalues. Pass std::cref(model)
 * to borrow a live model explicitly. For derivative checks only, keep reference
 * fixed while varying Sigma so that the random effects at each node stay
 * fixed. The Gaussian density ratio corrects for the change in covariance.
 */
template<class Model>
class rescale_problem final : public integrand {
  std::decay_t<Model> model;
  integrand const &inner_problem() const { return likelihood_detail::as_integrand(model); }
  arma::mat Sigma_chol;
  size_t width, p = 0, d = 0;
  bool second = false;
  arma::mat precision, score_map, correction;
  double offset = 0;

  void set_layout(likelihood_outputs);
  void prepare_scores(arma::mat const &S, arma::mat const &reference);
  double *rescale(double const *, simple_mem_stack<double> &) const;
  double log_ratio(double const *, size_t, double *gradient = nullptr) const;
  template<bool Hessian, bool Log>
  void eval_derivatives(double const *, size_t, double *, simple_mem_stack<double> &) const;

  template<bool Save>
  void eval_impl(double const *, size_t, double *, simple_mem_stack<double> &,
                 double *, size_t) const;

public:
  template<class T>
  rescale_problem(arma::mat const &Sigma, T &&inner);
  template<class T>
  rescale_problem(arma::mat const &Sigma, T &&inner, likelihood_outputs layout);
  template<class T>
  rescale_problem(arma::mat const &Sigma, T &&inner, likelihood_outputs layout,
                  arma::mat const &reference);

  size_t n_vars() const override { return Sigma_chol.n_cols; }
  size_t n_out() const override { return width; }
  size_t n_parameters() const {
    if(!d) throw std::logic_error("Specify a likelihood layout to count parameters");
    return d;
  }
  void eval(double const *x, size_t n, double * __restrict__ out,
            simple_mem_stack<double> &mem) const override {
    if(log_layout()) return integrand::eval(x, n, out, mem);
    eval_impl<false>(x, n, out, mem, nullptr, 0);
  }
  void eval_log(double const *x, size_t n, double * __restrict__ out,
                simple_mem_stack<double> &mem) const override {
    if(!log_layout()) return integrand::eval_log(x, n, out, mem);
    eval_impl<false>(x, n, out, mem, nullptr, 0);
  }
  void eval_with_points(double const *x, size_t n, double *out,
                        simple_mem_stack<double> &mem,
                        double *saved, size_t stride) const override {
    eval_impl<true>(x, n, out, mem, saved, stride);
  }
  double log_integrand(double const *, simple_mem_stack<double> &) const override;
  double log_integrand_grad_wrt_point(
    double const *, double *, simple_mem_stack<double> &) const override;
  void log_integrand_hess_wrt_point(
    double const *, double *, simple_mem_stack<double> &) const override;
  void post_process(double *, simple_mem_stack<double> &) const override;
};

template<class Model, class... Options>
rescale_problem(arma::mat const &, Model, Options...) -> rescale_problem<Model>;

} // namespace quadLik::gaussian

#include "detail/transform-impl.h"

#endif
