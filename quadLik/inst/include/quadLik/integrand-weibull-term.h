// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_INTEGRAND_WEIBULL_TERM_H
#define QUADLIK_INTEGRAND_WEIBULL_TERM_H

#include "quadrature.h"
#include "detail/term-input.h"
#include <armadillo>
#include <cmath>
#include <stdexcept>

namespace quadLik {

/**
 * Conditionally independent Weibull observations share u and shape.
 * Column i of Z gives log scale eta[i] + Z.col(i)^T u. Events contribute
 * densities and right-censored observations contribute survival probabilities.
 * With comp_grad, the cluster likelihood is followed by its derivatives
 * with respect to eta, shape and Z (column-major), in that order.
 * Borrow event or Z with std::cref. Keep event fixed because the constructor
 * precomputes the event count and log factor. It also combines time and eta.
 */
template<bool comp_grad = false>
class mixed_weibull_term final : public integrand {
  arma::vec log_ratio;
  detail::term_input<arma::vec> indicators;
  double const shape;
  detail::term_input<arma::mat> design;
  double log_factor = 0;
  size_t events = 0;

  // Return the conditional cluster log likelihood. Accumulate optional
  // parameter scores or point derivatives in the caller's buffers.
  double evaluate(double const *point, size_t stride, double *scores,
                  double *grad, double *hess) const {
    auto const &event = indicators.get();
    auto const &Z = design.get();
    size_t const n = event.n_elem, d = n_vars();
    double value = log_factor;
    double shape_score = events / shape;
    if(grad) std::fill_n(grad, d, 0.);
    if(hess) std::fill_n(hess, d*d, 0.);
    for(size_t i = 0; i < n; ++i) {
      auto const z = Z.colptr(i);
      double r = log_ratio[i];
      for(size_t j = 0; j < d; ++j)
        r -= z[j] * point[j * stride];
      double const log_q = shape * r, q = std::exp(log_q);
      // Avoid infinity minus infinity when the cumulative hazard overflows.
      if(event[i] && !std::isinf(q)) value += log_q;
      value -= q;
      double const diff = q - event[i], slope = shape * diff;
      if(scores) {
        scores[i * stride] = slope;
        shape_score -= diff * r;
      }
      if(grad)
        for(size_t j = 0; j < d; ++j)
          if(z[j] != 0) grad[j] += slope * z[j];
      if(hess)
        for(size_t j = 0; j < d; ++j)
          if(z[j] != 0)
            for(size_t k = 0; k < d; ++k)
              if(z[k] != 0) hess[k + j*d] -= shape * shape * q * z[j] * z[k];
    }
    if(scores) scores[n * stride] = shape_score;
    return value;
  }

public:
  template<class Events = arma::vec, class Matrix = arma::mat>
  mixed_weibull_term(arma::vec const &time, Events const &events_in, double shape,
                     arma::vec const &eta, Matrix const &Z_in):
    log_ratio(time.n_elem), indicators(events_in), shape(shape), design(Z_in) {
    auto const &event = indicators.get();
    auto const &Z = design.get();
    if(time.is_empty() || event.n_elem != time.n_elem || eta.n_elem != time.n_elem ||
       Z.n_cols != time.n_elem || Z.n_rows == 0)
      throw std::invalid_argument("Supply one time, event, offset and column of Z per observation");
    if(!(shape > 0) || !std::isfinite(shape) || !time.is_finite() || time.min() <= 0)
      throw std::invalid_argument("Supply positive finite times and shape");
    if(!eta.is_finite() || !Z.is_finite())
      throw std::invalid_argument("Supply finite offsets and coefficients");
    for(size_t i = 0; i < time.n_elem; ++i) {
      if(event[i] != 0 && event[i] != 1)
        throw std::invalid_argument("Event indicators must be zero or one");
      double const log_time = std::log(time[i]);
      log_ratio[i] = log_time - eta[i];
      if(event[i]) {
        ++events;
        log_factor += std::log(shape) - log_time;
      }
    }
  }

  template<class Loading = arma::vec>
  mixed_weibull_term(double time, bool event, double shape, double eta,
                     Loading const &z):
    mixed_weibull_term(arma::vec{time}, arma::vec{double(event)},
                       shape, arma::vec{eta}, z) {}

  size_t n_vars() const override { return design.get().n_rows; }
  size_t n_out() const override { return comp_grad ? 2 + log_ratio.n_elem + design.get().n_elem : 1; }

  void eval(double const *points, size_t n, double *out,
            simple_mem_stack<double> &) const override {
    for(size_t i = 0; i < n; ++i) {
      double *scores = comp_grad ? out + i + n : nullptr;
      double const value = std::exp(evaluate(points + i, n, scores, nullptr, nullptr));
      out[i] = value;
      if constexpr(comp_grad) {
        // Scale the scores only after all observations have contributed.
        for(size_t j = 0; j <= log_ratio.n_elem; ++j)
          scores[j*n] = value == 0 ? 0 : value * scores[j*n];
        double *dz = scores + (log_ratio.n_elem + 1)*n;
        for(size_t j = 0; j < log_ratio.n_elem; ++j)
          for(size_t k = 0; k < n_vars(); ++k)
            dz[(j*n_vars() + k)*n] = scores[j*n] * points[i + k*n];
      }
    }
  }

  double log_integrand(double const *point, simple_mem_stack<double> &) const override {
    return evaluate(point, 1, nullptr, nullptr, nullptr);
  }

  double log_integrand_grad(double const *point, double *grad,
                            simple_mem_stack<double> &) const override {
    return evaluate(point, 1, nullptr, grad, nullptr);
  }

  void log_integrand_hess(double const *point, double *hess,
                          simple_mem_stack<double> &) const override {
    evaluate(point, 1, nullptr, nullptr, hess);
  }
};

} // namespace quadLik

#endif
