// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_INTEGRAND_EXPECTED_SURVIVAL_H
#define QUADLIK_INTEGRAND_EXPECTED_SURVIVAL_H

#include "quadrature.h"
#include "detail/term-input.h"
#include <armadillo>

namespace quadLik {

/**
 * used to compute  the expected survival. Thus, it computes
 *
 *   g(U) = exp(-sum w_i[i] * exp(eta[i] + (M.U)[i]))
 *
 * given n weights and offsets w and eta and a matrix M of dimension n x R.
 *
 * The derivatives are computed w.r.t. the vector eta and the matrix M.
 * Pass std::cref for each array to borrow. Keep it alive and stable during use.
 */
template<bool comp_grad = false>
class expected_survival_term final : public integrand {
  detail::term_input<arma::vec> offsets, quadrature_weights;
  detail::term_input<arma::mat> design;

  size_t const v_n_vars = design.get().n_cols,
               v_n_out{comp_grad ? 1 + offsets.get().n_elem + design.get().n_elem : 1};

public:
  template<class Eta = arma::vec, class Weights = arma::vec, class Matrix = arma::mat>
  expected_survival_term(Eta const &eta, Weights const &weights, Matrix const &M);

  size_t n_vars() const { return v_n_vars; }
  size_t n_out() const { return v_n_out; }

  void eval_log
    (double const *points, size_t const n_points, double * __restrict__ outs,
     simple_mem_stack<double> &mem) const;

  double log_integrand
    (double const *point, simple_mem_stack<double> &mem) const;

  double log_integrand_grad_wrt_point
    (double const *point, double * __restrict__ grad,
     simple_mem_stack<double> &mem) const;

  void log_integrand_hess_wrt_point
    (double const *point, double *hess,
     simple_mem_stack<double> &mem) const;
};

} // namespace quadLik

#include "detail/integrand-expected-survival-impl.h"

#endif
