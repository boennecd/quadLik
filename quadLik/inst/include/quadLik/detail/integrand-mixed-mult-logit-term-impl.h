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

// Include the reference category (predictor zero) in the maximum.
// Subtract it before taking the difference with the log denominator.
template<bool comp_grad>
double mixed_mult_logit_term<comp_grad>::observation(
    size_t k, double const *point, size_t stride, double *prob) const {
  auto const offsets = eta.colptr(k);
  double maximum = 0.;
  for(size_t i = 0; i < n_vars(); ++i) {
    prob[i] = offsets[i] + point[i*stride];
    maximum = std::max(maximum, prob[i]);
  }
  auto const y = which_category[k];
  double const numerator = (y ? prob[y-1] : 0.) - maximum;
  double sum = std::exp(-maximum);
  for(size_t i = 0; i < n_vars(); ++i) {
    prob[i] = std::exp(prob[i] - maximum);
    sum += prob[i];
  }
  for(size_t i = 0; i < n_vars(); ++i) prob[i] /= sum;
  return numerator - std::log(sum);
}

template<bool comp_grad>
void mixed_mult_logit_term<comp_grad>::eval_log(
    double const *points, size_t n, double *out, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto prob = mem.get(n_vars());
  std::fill_n(out, n, 0.);
  for(size_t k = 0; k < eta.n_cols; ++k)
    for(size_t j = 0; j < n; ++j) {
      out[j] += observation(k, points+j, n, prob);
      if constexpr(comp_grad)
        for(size_t i = 0; i < n_vars(); ++i)
          out[j+(1+i+k*n_vars())*n] = (which_category[k] == i+1) - prob[i];
    }
}

template<bool comp_grad>
double mixed_mult_logit_term<comp_grad>::log_integrand(
    double const *point, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto prob = mem.get(n_vars());
  double value = 0.;
  for(size_t k = 0; k < eta.n_cols; ++k)
    value += observation(k, point, 1, prob);
  return value;
}

template<bool comp_grad>
double mixed_mult_logit_term<comp_grad>::log_integrand_grad(
    double const *point, double *grad, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto prob = mem.get(n_vars());
  double value = 0.;
  std::fill_n(grad, n_vars(), 0.);
  for(size_t k = 0; k < eta.n_cols; ++k) {
    value += observation(k, point, 1, prob);
    for(size_t i = 0; i < n_vars(); ++i)
      grad[i] += (which_category[k] == i+1) - prob[i];
  }
  return value;
}

template<bool comp_grad>
void mixed_mult_logit_term<comp_grad>::log_integrand_hess(
    double const *point, double *hess, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto prob = mem.get(n_vars());
  std::fill_n(hess, n_vars()*n_vars(), 0.);
  for(size_t k = 0; k < eta.n_cols; ++k) {
    observation(k, point, 1, prob);
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t i = 0; i < n_vars(); ++i)
        hess[i+j*n_vars()] += prob[i] * (prob[j] - (i == j));
  }
}

} // namespace quadLik

#endif
