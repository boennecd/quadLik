// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_TRANSFORM_H
#define QUADLIK_GAUSSIAN_TRANSFORM_H

#include "../quadrature.h"
#include <armadillo>
#include "../detail/blas.h"
#include <psqn-bfgs.h>

namespace quadLik::gaussian {

/**
 * Takes the integral
 *
 *   int phi(x)g(x)dx
 *
 * and makes is adaptive by working with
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
class adaptive_problem final : public integrand  {
  integrand const &problem;
  size_t const v_n_vars{problem.n_vars()},
               v_n_out{problem.n_out()};

  /**
   * the Cholesky decomposition of the -H^(-1) where H is the Hessian at the
   * mode
   */
  arma::mat C;
  /// the mode
  arma::vec mu;
  double log_jacobian = 0.;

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

  size_t n_vars() const override { return v_n_vars; }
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
  template<bool Hessian, bool Log>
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

  double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const override;

  double log_integrand_grad_wrt_point
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const override;

  void log_integrand_hess_wrt_point
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const override;

  void post_process(double *res, simple_mem_stack<double> &mem) const override;
};

} // namespace quadLik::gaussian

#include "detail/transform-impl.h"

#endif
