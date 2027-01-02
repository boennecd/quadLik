// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_QUADRATURE_IMPL_H
#define QUADLIK_DETAIL_QUADRATURE_IMPL_H


namespace quadLik::integrands {

template<class... Factors>
template<class... Args>
likelihood_product<Factors...>::likelihood_product(likelihood_outputs layout, Args&&... values):
  integrand(layout), factors(std::forward<Args>(values)...) {
  size_t parameters = 0, index = 0;
  factors.each([&](integrand const &factor) {
    if(!index) v_n_vars = factor.n_vars();
    if(factor.n_vars() != v_n_vars)
      throw std::invalid_argument("All factors must have the same dimension");
    auto const width = factor.n_out();
    if(!factor.log_layout() || (width > 1 && factor.log_layout() != layout))
      throw std::invalid_argument("Each factor must supply eval_log() with the product layout");
    max_width = std::max(max_width, width);
    auto const count = likelihood_detail::parameter_count(width, layout);
    factors.counts[index++] = count;
    parameters += count;
    v_n_out = likelihood_detail::output_count(parameters, layout);
  });
}

template<class... Factors>
inline void likelihood_product<Factors...>::eval_log(
    double const *points, size_t n, double * __restrict__ out,
    simple_mem_stack<double> &mem) const {
  auto const layout = *log_layout();
  auto const d = likelihood_detail::parameter_count(v_n_out, layout);
  std::fill_n(out, n, 0.);
  if(factors.counts.empty() || !n) return;
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ factor = mem.get(n * max_width);
  // Cross-factor log curvature is zero. The outer product of scores
  // supplies the mixed derivatives when the batch is exponentiated.
  bool const second = layout == likelihood_outputs::value_gradient_hessian;
  if(second) std::fill_n(out + (1+d)*n, d*d*n, 0.);
  size_t offset = 0, index = 0;
  factors.each([&](integrand const &problem) {
    {
      simple_mem_stack<double>::scope callback(mem);
      problem.eval_log(points, n, factor, mem);
    }
    for(size_t k = 0; k < n; ++k) out[k] += factor[k];
    size_t const p = factors.counts[index++];
    std::copy_n(factor+n, p*n, out + (1+offset)*n);
    if(second)
      for(size_t j = 0; j < p; ++j)
        std::copy_n(factor + (1+p+j*p)*n, p*n,
                    out + (1+d+offset+(offset+j)*d)*n);
    offset += p;
  });
}

template<class... Factors>
inline double likelihood_product<Factors...>::log_integrand
  (double const *point, simple_mem_stack<double> &mem) const {
  double out{};
  factors.each([&](integrand const &problem) {
    simple_mem_stack<double>::scope callback_memory(mem);
    out += problem.log_integrand(point, mem);
  });
  return out;
}

template<class... Factors>
inline double likelihood_product<Factors...>::log_integrand_grad_wrt_point
  (double const *point, double * __restrict__ grad,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const grad_inner{mem.get(n_vars())};

  std::fill(grad, grad + n_vars(), 0);
  double out{};
  factors.each([&](integrand const &problem) {
    simple_mem_stack<double>::scope callback_memory(mem);
    out += problem.log_integrand_grad_wrt_point(point, grad_inner, mem);
    for(size_t i = 0; i < n_vars(); ++i)
      grad[i] += grad_inner[i];
  });
  return out;
}

template<class... Factors>
inline void likelihood_product<Factors...>::log_integrand_hess_wrt_point
  (double const *point, double *hess,
   simple_mem_stack<double> &mem) const {
  size_t const n_vars_sq{n_vars() * n_vars()};
  simple_mem_stack<double>::scope scratch(mem);
  double * const hess_inner{mem.get(n_vars_sq)};

  std::fill(hess, hess + n_vars_sq, 0);
  factors.each([&](integrand const &problem) {
    simple_mem_stack<double>::scope callback_memory(mem);
    problem.log_integrand_hess_wrt_point(point, hess_inner, mem);
    for(size_t i = 0; i < n_vars_sq; ++i)
      hess[i] += hess_inner[i];
  });
}

template<class... Factors>
inline void likelihood_product<Factors...>::post_process
(double *res, simple_mem_stack<double> &mem) const {
  if(*log_layout() == likelihood_outputs::value_gradient_hessian) return; // All Hessian blocks are complete at each point.
  double const integral{res[0]};
  res += 1;

  factors.each([&](integrand const &problem) {
    size_t const p_n_out{problem.n_out()};
    if(p_n_out < 2)
      return;

    simple_mem_stack<double>::scope scratch(mem);
    double * const cp{mem.get(p_n_out)};

    cp[0] = integral;
    std::copy(res, res + p_n_out - 1, cp + 1);
    simple_mem_stack<double>::scope callback_memory(mem);
    problem.post_process(cp, mem);

    if(cp[0] != integral)
      throw std::runtime_error("post_process changed the first element");
    std::copy(cp + 1, cp + p_n_out, res);
    res += p_n_out - 1;
  });
}

} // namespace quadLik::integrands

#endif
