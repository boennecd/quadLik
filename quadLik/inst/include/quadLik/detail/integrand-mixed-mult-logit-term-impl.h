// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_INTEGRAND_MIXED_MULT_LOGIT_TERM_IMPL_H
#define QUADLIK_INTEGRAND_MIXED_MULT_LOGIT_TERM_IMPL_H


namespace quadLik {

template<bool comp_grad>
template<class Eta, class Categories>
mixed_mult_logit_term<comp_grad>::mixed_mult_logit_term
  (Eta const &eta, Categories const &which_category):
  integrand(likelihood_outputs::value_gradient),
  offsets(eta), categories(which_category) {
  if(categories.get().n_elem != offsets.get().n_cols)
    throw std::invalid_argument("which_category.n_elem != eta.n_cols");
  for(arma::uword i : categories.get())
    if(i > offsets.get().n_rows)
      throw std::invalid_argument
        ("which_category has entries with i > eta.n_rows");
}

template<bool comp_grad>
void mixed_mult_logit_term<comp_grad>::observation(
    size_t k, double const *points, size_t n,
    double * __restrict__ value, double * __restrict__ prob,
    double * __restrict__ maximum, double * __restrict__ sum,
    bool normalize) const {
  auto const column = offsets.get().colptr(k);
  std::fill_n(maximum, n, 0.); // Include the reference category.
  for(size_t i = 0; i < n_vars(); ++i) {
    auto lp = prob + i*n;
    for(size_t j = 0; j < n; ++j) {
      lp[j] = column[i] + points[j+i*n];
      maximum[j] = std::max(maximum[j], lp[j]);
    }
  }
  auto const y = categories.get()[k];
  for(size_t j = 0; j < n; ++j) {
    double reference = 0.;
    if(maximum[j] > 1. / std::sqrt(std::numeric_limits<double>::epsilon())) {
      // Large logits can round to the same value. Subtract their common
      // scale before restoring the rounding error of each sum (FastTwoSum).
      reference = -maximum[j];
      maximum[j] = reference;
      for(size_t i = 0; i < n_vars(); ++i) {
        double a = column[i], b = points[j+i*n];
        if(std::abs(a) < std::abs(b)) std::swap(a, b);
        double &lp = prob[j+i*n];
        double const error = (a - lp) + b;
        lp = (lp + reference) + error;
        maximum[j] = std::max(maximum[j], lp);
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
  for(size_t k = 0; k < offsets.get().n_cols; ++k) {
    // The value occupies column zero. Each probability block starts after it.
    auto prob = comp_grad ? out + (1+k*n_vars())*n : tmp;
    observation(k, points, n, out, prob, maximum, sum, comp_grad);
    if constexpr(comp_grad)
      for(size_t i = 0; i < n_vars(); ++i) {
        double const indicator = categories.get()[k] == i+1;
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
  for(size_t k = 0; k < offsets.get().n_cols; ++k)
    value += observation(k, point, prob);
  return value;
}

template<bool comp_grad>
double mixed_mult_logit_term<comp_grad>::log_integrand_grad_wrt_point(
    double const *point, double * __restrict__ grad,
    simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ prob = mem.get(n_vars());
  double value = 0.;
  std::fill_n(grad, n_vars(), 0.);
  for(size_t k = 0; k < offsets.get().n_cols; ++k) {
    value += observation(k, point, prob);
    for(size_t i = 0; i < n_vars(); ++i)
      grad[i] += (categories.get()[k] == i+1) - prob[i];
  }
  return value;
}

template<bool comp_grad>
void mixed_mult_logit_term<comp_grad>::log_integrand_hess_wrt_point(
    double const *point, double *hess, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ prob = mem.get(n_vars());
  std::fill_n(hess, n_vars()*n_vars(), 0.);
  for(size_t k = 0; k < offsets.get().n_cols; ++k) {
    observation(k, point, prob);
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t i = 0; i < n_vars(); ++i)
        hess[i+j*n_vars()] += prob[i] * (prob[j] - (i == j));
  }
}

} // namespace quadLik

#endif
