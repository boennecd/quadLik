// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_INTEGRAND_MIXED_MULT_LOGIT_TERM_IMPL_H
#define QUADLIK_INTEGRAND_MIXED_MULT_LOGIT_TERM_IMPL_H


namespace quadLik {

template<bool comp_grad>
mixed_mult_logit_term<comp_grad>::mixed_mult_logit_term
  (arma::mat const &eta, arma::uvec const &which_category):
  integrand(likelihood_outputs::value_gradient), eta{eta}, which_category{which_category} {
  if(which_category.n_elem != eta.n_cols)
    throw std::invalid_argument("which_category.n_elem != eta.n_cols");
  for(arma::uword i : which_category)
    if(i > eta.n_rows)
      throw std::invalid_argument
        ("which_category has entries with i > eta.n_rows");
}

// Center the offsets before adding the random effects. Otherwise a shared
// offset such as 1e20 can round away the entire difference between nodes.
// Center again at each node, including the reference category in both steps.
template<bool comp_grad>
void mixed_mult_logit_term<comp_grad>::observation(
    size_t k, double const *points, size_t n,
    double * __restrict__ value, double * __restrict__ prob,
    double * __restrict__ maximum, double * __restrict__ sum,
    bool normalize) const {
  auto const offsets = eta.colptr(k);
  double center = 0.;
  for(size_t i = 0; i < n_vars(); ++i) center = std::max(center, offsets[i]);
  std::fill_n(maximum, n, -center);
  for(size_t i = 0; i < n_vars(); ++i) {
    double const offset = offsets[i] - center;
    auto lp = prob + i*n;
    for(size_t j = 0; j < n; ++j) {
      lp[j] = offset + points[j+i*n];
      maximum[j] = std::max(maximum[j], lp[j]);
    }
  }
  auto const y = which_category[k];
  // Only retry if centering can lose more than sqrt(epsilon) in a logit
  // difference and the uncentered maximum is closer to zero.
  double const limit = std::max(center / 2., 1. / std::sqrt(std::numeric_limits<double>::epsilon()));
  for(size_t j = 0; j < n; ++j) {
    double reference = -center;
    if(maximum[j] < -limit) {
      // The random effects cancel the large offset. Add them first.
      reference = maximum[j] = 0.;
      for(size_t i = 0; i < n_vars(); ++i) {
        prob[j+i*n] = offsets[i] + points[j+i*n];
        maximum[j] = std::max(maximum[j], prob[j+i*n]);
      }
    }
    sum[j] = std::exp(reference - maximum[j]);
    value[j] += (y ? prob[j+(y-1)*n] : reference) - maximum[j];
  }
  for(size_t i = 0; i < n_vars(); ++i) {
    auto lp = prob + i*n;
    for(size_t j = 0; j < n; ++j) {
      lp[j] = std::exp(lp[j] - maximum[j]);
      sum[j] += lp[j];
    }
  }
  for(size_t j = 0; j < n; ++j) {
    value[j] -= std::log(sum[j]);
    if(normalize) sum[j] = 1./sum[j];
  }
  if(normalize)
    for(size_t i = 0; i < n_vars(); ++i)
      for(size_t j = 0; j < n; ++j)
        prob[j+i*n] *= sum[j];
}

template<bool comp_grad>
double mixed_mult_logit_term<comp_grad>::observation(
    size_t k, double const *point, double *prob) const {
  double value = 0., maximum, sum;
  observation(k, point, 1, &value, prob, &maximum, &sum, true);
  return value;
}

template<bool comp_grad>
void mixed_mult_logit_term<comp_grad>::eval_log(
    double const *points, size_t n, double * __restrict__ out,
    simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto maximum = mem.get(n), sum = mem.get(n);
  auto tmp = comp_grad ? nullptr : mem.get(n*n_vars());
  std::fill_n(out, n, 0.);
  for(size_t k = 0; k < eta.n_cols; ++k) {
    // The value occupies column zero. Each probability block starts after it.
    auto prob = comp_grad ? out + (1+k*n_vars())*n : tmp;
    observation(k, points, n, out, prob, maximum, sum, comp_grad);
    if constexpr(comp_grad)
      for(size_t i = 0; i < n_vars(); ++i) {
        double const indicator = which_category[k] == i+1;
        for(size_t j = 0; j < n; ++j)
          prob[j+i*n] = indicator - prob[j+i*n];
      }
  }
}

template<bool comp_grad>
double mixed_mult_logit_term<comp_grad>::log_integrand(
    double const *point, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ prob = mem.get(n_vars());
  double value = 0.;
  for(size_t k = 0; k < eta.n_cols; ++k)
    value += observation(k, point, prob);
  return value;
}

template<bool comp_grad>
double mixed_mult_logit_term<comp_grad>::log_integrand_grad(
    double const *point, double * __restrict__ grad,
    simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ prob = mem.get(n_vars());
  double value = 0.;
  std::fill_n(grad, n_vars(), 0.);
  for(size_t k = 0; k < eta.n_cols; ++k) {
    value += observation(k, point, prob);
    for(size_t i = 0; i < n_vars(); ++i)
      grad[i] += (which_category[k] == i+1) - prob[i];
  }
  return value;
}

template<bool comp_grad>
void mixed_mult_logit_term<comp_grad>::log_integrand_hess(
    double const *point, double *hess, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ prob = mem.get(n_vars());
  std::fill_n(hess, n_vars()*n_vars(), 0.);
  for(size_t k = 0; k < eta.n_cols; ++k) {
    observation(k, point, prob);
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t i = 0; i < n_vars(); ++i)
        hess[i+j*n_vars()] += prob[i] * (prob[j] - (i == j));
  }
}

} // namespace quadLik

#endif
