// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_QUADRATURE_IMPL_H
#define QUADLIK_DETAIL_QUADRATURE_IMPL_H


namespace quadLik::integrands {

inline likelihood_product::likelihood_product
  (std::vector<integrand const *> const &factors, likelihood_outputs layout):
  integrand(layout), problems(factors) {
  size_t parameters = 0;
  for(auto p : problems) {
    if(!p) throw std::invalid_argument("Null likelihood factor");
    if(counts.empty()) v_n_vars = p->n_vars();
    if(p->n_vars() != v_n_vars)
      throw std::invalid_argument("All factors must have the same dimension");
    if(!p->log_layout() || (p->n_out() > 1 && p->log_layout() != layout))
      throw std::invalid_argument("Each factor must supply eval_log() with the product layout");
    auto const width = p->n_out();
    max_width = std::max(max_width, width);
    counts.push_back(likelihood_detail::parameter_count(width, layout));
    parameters += counts.back();
    v_n_out = likelihood_detail::output_count(parameters, layout);
  }
}

inline void likelihood_product::eval_log(
    double const *points, size_t n, double * __restrict__ out,
    simple_mem_stack<double> &mem) const {
  auto const layout = *log_layout();
  auto const d = likelihood_detail::parameter_count(v_n_out, layout);
  std::fill_n(out, n, 0.);
  if(problems.empty() || !n) return;
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ factor = mem.get(n * max_width);
  // Cross-factor log curvature is zero. The outer product of scores
  // supplies the mixed derivatives when the batch is exponentiated.
  bool const second = layout == likelihood_outputs::value_gradient_hessian;
  if(second) std::fill_n(out + (1+d)*n, d*d*n, 0.);
  size_t offset = 0;
  for(size_t f = 0; f < problems.size(); ++f) {
    {
      simple_mem_stack<double>::scope callback(mem);
      problems[f]->eval_log(points, n, factor, mem);
    }
    for(size_t k = 0; k < n; ++k) out[k] += factor[k];
    size_t const p = counts[f];
    std::copy_n(factor+n, p*n, out + (1+offset)*n);
    if(second)
      for(size_t j = 0; j < p; ++j)
        std::copy_n(factor + (1+p+j*p)*n, p*n,
                    out + (1+d+offset+(offset+j)*d)*n);
    offset += p;
  }
}

inline double likelihood_product::log_integrand
  (double const *point, simple_mem_stack<double> &mem) const {
  double out{};
  for(auto p : problems) {
    simple_mem_stack<double>::scope callback_memory(mem);
    out += p->log_integrand(point, mem);
  }
  return out;
}

inline double likelihood_product::log_integrand_grad_wrt_point
  (double const *point, double * __restrict__ grad,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const grad_inner{mem.get(n_vars())};


  std::fill(grad, grad + n_vars(), 0);
  double out{};
  for(auto p : problems){
    simple_mem_stack<double>::scope callback_memory(mem);
    out += p->log_integrand_grad_wrt_point(point, grad_inner, mem);
    for(size_t i = 0; i < n_vars(); ++i)
      grad[i] += grad_inner[i];
  }
  return out;
}

inline void likelihood_product::log_integrand_hess_wrt_point
  (double const *point, double *hess,
   simple_mem_stack<double> &mem) const {
  size_t const n_vars_sq{n_vars() * n_vars()};
  simple_mem_stack<double>::scope scratch(mem);
  double * const hess_inner{mem.get(n_vars_sq)};


  std::fill(hess, hess + n_vars_sq, 0);
  for(auto p : problems){
    simple_mem_stack<double>::scope callback_memory(mem);
    p->log_integrand_hess_wrt_point(point, hess_inner, mem);
    for(size_t i = 0; i < n_vars_sq; ++i)
      hess[i] += hess_inner[i];
  }
}

inline void likelihood_product::post_process
(double *res, simple_mem_stack<double> &mem) const {
  if(*log_layout() == likelihood_outputs::value_gradient_hessian) return; // All Hessian blocks are complete at each point.
  double const integral{res[0]};
  res += 1;

  for(auto p : problems){
    size_t const p_n_out{p->n_out()};
    if(p_n_out < 2)
      continue;

    simple_mem_stack<double>::scope scratch(mem);
    double * const cp{mem.get(p_n_out)};

    cp[0] = integral;
    std::copy(res, res + p_n_out - 1, cp + 1);
    simple_mem_stack<double>::scope callback_memory(mem);
    p->post_process(cp, mem);

    if(cp[0] != integral)
      throw std::runtime_error("post_process changed the first element");
    std::copy(cp + 1, cp + p_n_out, res);
    res += p_n_out - 1;
  }
}

} // namespace quadLik::integrands

#endif
