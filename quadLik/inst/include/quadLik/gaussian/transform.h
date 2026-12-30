// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_TRANSFORM_H
#define QUADLIK_GAUSSIAN_TRANSFORM_H

#include "../quadrature.h"
#include <armadillo>
#include "../detail/blas.h"
#include <psqn-bfgs.h>

namespace quadLik::gaussian {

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
    double rel_eps = 1e-6, PSQN::psqn_uint max_it = 1000L,
    double c1 = .0001, double c2 = .9, double gr_tol = -1);

  /// Copy a finite mode and lower triangular factor with positive diagonal.
  /// Invalid inputs throw std::invalid_argument. This path does not fit a mode.
  adaptive_transform(arma::vec const &mode, arma::mat const &lower_factor);

  size_t n_vars() const { return mu.n_elem; }
  arma::vec const &mode() const { return mu; }
  arma::mat const &lower_factor() const { return L; }
  double log_det() const { return log_jacobian; }
  adaptation_status status() const { return state; }

  /// x and u are column-major n by n_vars() matrices with one node per row.
  /// Write log|det L| + (x'x - u'u)/2 per node to log_weights[n].
  /// Supply three disjoint buffers. No quadrature weights are included.
  /// If you call apply() inside eval(), also override eval_with_points()
  /// to save u with the supplied stride. The default saves x before eval().
  void apply(double const *x, size_t n, double *u, double *log_weights) const;
};

/**
 * Borrow the integrand and own the transform. Multiply every output of
 * eval() by the Jacobian and normal density ratio. For log-scale evaluation,
 * use adaptive_transform::apply() directly instead.
 */
class adaptive_problem final : public integrand {
  integrand const &problem;
  size_t const v_n_out{problem.n_out()};
  adaptive_transform mapping;

  template<bool Save>
  void eval_impl(double const *, size_t, double *, simple_mem_stack<double> &,
                 double *, size_t) const;

public:
  /// class used to find the mode
  class mode_problem final : public PSQN::problem {
    integrand const &problem;
    simple_mem_stack<double> &mem;
    PSQN::psqn_uint const v_n_vars = problem.n_vars();

  public:
    mode_problem(integrand const &problem, simple_mem_stack<double> &mem);

    PSQN::psqn_uint size() const { return v_n_vars; }
    double func(double const *val);

    double grad(double const * __restrict__ val,
                double       * __restrict__ gr);
    void hess(double const *val, double *out);
  };

  adaptive_problem
    (integrand const &problem, simple_mem_stack<double> &mem,
     double const rel_eps = 1e-6, PSQN::psqn_uint const max_it = 1000L,
     double const c1 = .0001, double const c2 = .9, double const gr_tol = -1);

  /// Reuse a transform with any output count and the same input dimension.
  adaptive_problem(integrand const &problem, adaptive_transform const &transform);

  adaptive_transform const &transform() const { return mapping; }
  size_t n_vars() const override { return mapping.n_vars(); }
  size_t n_out() const override { return v_n_out; }

  void eval(double const *x, size_t n, double *out,
            simple_mem_stack<double> &mem) const override {
    eval_impl<false>(x, n, out, mem, nullptr, 0);
  }
  void eval_with_points(double const *x, size_t n, double *out,
                        simple_mem_stack<double> &mem,
                        double *saved, size_t stride) const override {
    eval_impl<true>(x, n, out, mem, saved, stride);
  }

  void post_process(double *res, simple_mem_stack<double> &mem) const override;
};

/**
 * Evaluate a conditional model under N(0, Sigma). The two-argument
 * constructor forwards all outputs and post-processing of the inner model.
 * Supply a likelihood layout to append the unique covariance parameters
 * in lower-triangle column order. The inner eval() must return raw values,
 * gradients and (for the Hessian layout) full column-major Hessians.
 *
 * With a gradient and no reference, eval() stores weighted second moments.
 * integrate() calls post_process() to convert them to covariance derivatives.
 * The Hessian and fixed-reference paths compute all derivatives at each node.
 *
 * The inner model is borrowed. For derivative checks only, keep reference
 * fixed while varying Sigma so that the random effects at each node stay
 * fixed. The Gaussian density ratio corrects for the change in covariance.
 */
class rescale_problem final : public integrand {
  arma::mat const Sigma_chol;
  integrand const &inner_problem;
  size_t width, p = 0, d = 0;
  bool second = false;
  arma::mat precision, score_map, correction;
  double offset = 0;

  void set_layout(likelihood_outputs);
  void prepare_scores(arma::mat const &S, arma::mat const &reference);
  double *rescale(double const *, simple_mem_stack<double> &) const;
  double log_ratio(double const *, size_t, double *gradient = nullptr) const;
  template<bool Hessian>
  void eval_derivatives(double const *, size_t, double *, simple_mem_stack<double> &) const;

  template<bool Save>
  void eval_impl(double const *, size_t, double *, simple_mem_stack<double> &,
                 double *, size_t) const;

public:
  rescale_problem(arma::mat const &Sigma, integrand const &inner);
  rescale_problem(arma::mat const &Sigma, integrand const &inner, likelihood_outputs layout);
  rescale_problem(arma::mat const &Sigma, integrand const &inner, likelihood_outputs layout,
                  arma::mat const &reference);
  template<class... Args>
  rescale_problem(arma::mat const &, integrand const &&, Args&&...) = delete;

  size_t n_vars() const override { return Sigma_chol.n_cols; }
  size_t n_out() const override { return width; }
  size_t n_parameters() const {
    if(!d) throw std::logic_error("Specify a likelihood layout to count parameters");
    return d;
  }
  void eval(double const *x, size_t n, double *out,
            simple_mem_stack<double> &mem) const override {
    eval_impl<false>(x, n, out, mem, nullptr, 0);
  }
  void eval_with_points(double const *x, size_t n, double *out,
                        simple_mem_stack<double> &mem,
                        double *saved, size_t stride) const override {
    eval_impl<true>(x, n, out, mem, saved, stride);
  }
  double log_integrand(double const *, simple_mem_stack<double> &) const override;
  double log_integrand_grad(double const *, double *, simple_mem_stack<double> &) const override;
  void log_integrand_hess(double const *, double *, simple_mem_stack<double> &) const override;
  void post_process(double *, simple_mem_stack<double> &) const override;
};

/**
 * With comp_grad, append the mean gradient, then unique covariance
 * derivatives in lower-triangle column order. The integral is
 *
 *   A = int phi(x; m, Sigma)g(x) dx = int phi(x)g(C.x + m) dx
 *
 * The derivatives are w.r.t. Sigma and m. The derivatives for m are first.
 * This requires that we compute
 *
 *   int x phi(x)g(C.x + m)dx
 */
template<bool comp_grad = false>
class rescale_shift_problem final : public integrand  {
  arma::vec const &m;
  arma::mat const Sigma_chol;
  integrand const &inner_problem;

  size_t const v_n_vars = Sigma_chol.n_cols,
    n_out_inner{inner_problem.n_out()},
    v_n_out{comp_grad ? n_out_inner + v_n_vars + v_n_vars * (v_n_vars + 1) / 2
                      : n_out_inner};

  double * rescale_center
    (double const *point, simple_mem_stack<double> &mem) const;

  template<bool Save>
  void eval_impl(double const *, size_t, double *, simple_mem_stack<double> &,
                 double *, size_t) const;

public:
  rescale_shift_problem
    (arma::mat const &Sigma, arma::vec const &m,
     integrand const &inner_problem);

  size_t n_vars() const override { return v_n_vars; }
  size_t n_out() const override { return v_n_out; }

  void eval(double const *x, size_t n, double *out,
            simple_mem_stack<double> &mem) const override {
    eval_impl<false>(x, n, out, mem, nullptr, 0);
  }
  void eval_with_points(double const *x, size_t n, double *out,
                        simple_mem_stack<double> &mem,
                        double *saved, size_t stride) const override {
    eval_impl<true>(x, n, out, mem, saved, stride);
  }

  double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const override;

  double log_integrand_grad
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const override;

  void log_integrand_hess
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const override;

  void post_process(double *res, simple_mem_stack<double> &mem) const override;
};

} // namespace quadLik::gaussian

#include "detail/transform-impl.h"

#endif
