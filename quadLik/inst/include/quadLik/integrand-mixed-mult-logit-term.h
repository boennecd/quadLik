// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_INTEGRAND_MIXED_MULT_LOGIT_TERM_H
#define QUADLIK_INTEGRAND_MIXED_MULT_LOGIT_TERM_H

#include "quadrature.h"
#include "detail/term-input.h"
#include <armadillo>

namespace quadLik {

/**
 * computes the likelihood of a mixed multinomial term for a cluster. That is,
 * if there K groups, the probability that outcome i is in level k > 0 given the
 * random effects is
 *
 *   exp(eta[i, k - 1] + u[k - 1]) /
 *     (1 + sum_(j = 1)^K exp(eta[i, j - 1] + u[j - 1]))
 *
 *  and the probability of the reference level, k = 0, is
 *
 *    1 / (1 + sum_(j = 1)^K exp(eta[i, j - 1] + u[j - 1]))
 *
 *  If the gradient is required, the first output is the integral and the next
 *  elements are the gradients w.r.t. the eta matrix.
 *  Pass std::cref for each array to borrow. Keep dimensions and categories fixed.
 */
template<bool comp_grad = false>
class mixed_mult_logit_term final : public integrand {
  /**
   * the fixed offsets in the linear predictor stored
   * (K - 1) x <number of outcomes> matrix
   */
  detail::term_input<arma::mat> offsets;
  // The category of each outcome is zero indexed.
  detail::term_input<arma::uvec> categories;

  size_t const v_n_vars = offsets.get().n_rows,
               v_n_out{comp_grad ? 1 + offsets.get().n_elem : 1};

  void observation(size_t k, double const *points, size_t n,
                   double * __restrict__ value, double * __restrict__ prob,
                   double * __restrict__ maximum, double * __restrict__ sum,
                   bool normalize) const;
  double observation(size_t k, double const *point, double *prob) const;
public:
  template<class Eta = arma::mat, class Categories = arma::uvec>
  mixed_mult_logit_term(Eta const &eta, Categories const &which_category);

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

#include "detail/integrand-mixed-mult-logit-term-impl.h"

#endif
