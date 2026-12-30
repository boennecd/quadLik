// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_TRANSFORM_H
#define QUADLIK_GAUSSIAN_TRANSFORM_H

#include "../quadrature.h"
#include <armadillo>
#include <type_traits>
#include "../detail/blas.h"
#include <psqn-bfgs.h>

namespace quadLik::gaussian {

namespace detail {
// Keep a concrete wrapper type available when the inner type is unknown.
// A move transfers the one allocation for the whole model. An explicit
// reference wrapper needs no allocation.
class any_integrand {
  std::unique_ptr<integrand> owned;
  integrand const *borrowed = nullptr;
public:
  template<class T, std::enable_if_t<std::is_base_of_v<integrand, std::decay_t<T>>, int> = 0>
  any_integrand(T &&value):
    owned(std::make_unique<std::decay_t<T>>(std::forward<T>(value))) {}

  template<class T>
  any_integrand(std::reference_wrapper<T> value): borrowed(std::addressof(value.get())) {}

  operator integrand const &() const { return owned ? *owned : *borrowed; }
};
} // namespace detail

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

/**
 * Takes the integral
 *
 *   int phi(x)g(x)dx
 *
 * and makes it adaptive by working with
 *
 *   int phi(x, mu, Psi)phi(x, mu, Psi)^(-1)phi(x)g(x)dx
 *
 * where mu is the mode of the log of the integrand and Psi is the inverse of
 * the negative Hessian of the log of the integrand. This is then transformed to
 *
 *   |Psi|^(1/2)int phi(x)[phi(x)^(-1)phi(mu + C.x)g(mu + C.x)]dx
 *                        |-----------------------------------|
 *                                        h(x)
 *
 * where C.C^T = Psi is the Cholesky decomposition of Psi.
 */
template<class Model>
class adaptive_model final : public integrand {
  std::decay_t<Model> model;
  integrand const &problem() const { return likelihood_detail::as_integrand(model); }
  size_t const v_n_vars{problem().n_vars()},
               v_n_out{problem().n_out()};

  /**
   * the Cholesky decomposition of the -H^(-1) where H is the Hessian at the
   * mode
   */
  arma::mat C;
  /// the mode
  arma::vec mu;
  /// the square root of the determinant of C^T.C
  double sq_C_deter;

  template<bool Save>
  void eval_impl(double const *, size_t, double *, simple_mem_stack<double> &,
                 double *, size_t) const;

public:
  using mode_problem = gaussian::mode_problem;

  template<class T>
  adaptive_model
    (T &&problem, simple_mem_stack<double> &mem,
     double const rel_eps = 1e-6, PSQN::psqn_uint const max_it = 1000L,
     double const c1 = .0001, double const c2 = .9, double const gr_tol = -1);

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

  void post_process(double *res, simple_mem_stack<double> &mem) const override;
};

template<class Model, class... Options>
adaptive_model(Model, simple_mem_stack<double> &, Options...) -> adaptive_model<Model>;

/// Use adaptive_model for inline storage. This type also preserves
/// adaptive_problem::mode_problem for callers that run their own optimizer.
using adaptive_problem = adaptive_model<detail::any_integrand>;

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
  template<bool Hessian>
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

template<class Model, class... Options>
rescale_problem(arma::mat const &, Model, Options...) -> rescale_problem<Model>;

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
template<bool comp_grad = false, class Model = detail::any_integrand>
class rescale_shift_problem final : public integrand  {
  arma::vec m;
  arma::mat Sigma_chol;
  std::decay_t<Model> model;
  integrand const &inner_problem() const { return likelihood_detail::as_integrand(model); }

  size_t const v_n_vars = Sigma_chol.n_cols,
    n_out_inner{inner_problem().n_out()},
    v_n_out{comp_grad ? n_out_inner + v_n_vars + v_n_vars * (v_n_vars + 1) / 2
                      : n_out_inner};

  double * rescale_center
    (double const *point, simple_mem_stack<double> &mem) const;

  template<bool Save>
  void eval_impl(double const *, size_t, double *, simple_mem_stack<double> &,
                 double *, size_t) const;

public:
  template<class T>
  rescale_shift_problem(arma::mat const &Sigma, arma::vec const &m, T &&inner);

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

template<class Model>
rescale_shift_problem(arma::mat const &, arma::vec const &, Model)
  -> rescale_shift_problem<false, Model>;

} // namespace quadLik::gaussian

#include "detail/transform-impl.h"

#endif
