// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_QUADRATURE_IMPL_H
#define QUADLIK_DETAIL_QUADRATURE_IMPL_H


namespace quadLik::integrands {

template<class... Factors>
template<class... Args>
likelihood_product<Factors...>::likelihood_product(likelihood_outputs layout, Args&&... values):
  factors(std::forward<Args>(values)...),
  hessian(layout == likelihood_outputs::value_gradient_hessian) {
  size_t parameters = 0, index = 0;
  factors.each([&](integrand const &factor) {
    if(!index) v_n_vars = factor.n_vars();
    if(factor.n_vars() != v_n_vars)
      throw std::invalid_argument("All factors must have the same dimension");
    auto const width = factor.n_out();
    parameters += likelihood_detail::parameter_count(width, layout);
    v_n_out = likelihood_detail::output_count(parameters, layout);
    factors.widths[index++] = width;
  });
}

// Accumulate both layouts in factor order without dividing by any factor.
// All partial products and their derivatives must fit in a double.
template<class... Factors>
template<bool Hessian>
inline void likelihood_product<Factors...>::eval_product(
    double const *points, size_t n, double *out, simple_mem_stack<double> &mem) const {
  constexpr auto layout = Hessian ? likelihood_outputs::value_gradient_hessian :
                                    likelihood_outputs::value_gradient;
  auto const d = likelihood_detail::parameter_count(v_n_out, layout);
  std::fill_n(out, n, 1.);
  auto const &n_outs = factors.widths;
  if(n_outs.empty() || !n) return;
  simple_mem_stack<double>::scope scratch(mem);
  auto const max_width = *std::max_element(n_outs.begin(), n_outs.end());
  auto const factor = mem.get(n * max_width);

  size_t offset = 0, f = 0;
  factors.each([&](integrand const &problem) {
    auto const p = likelihood_detail::parameter_count(n_outs[f++], layout);
    {
      simple_mem_stack<double>::scope callback(mem);
      problem.eval(points, n, factor, mem);
    }

    // Each new column is one previous column times one factor column.
    auto multiply = [&](size_t dest, size_t prev, size_t input) {
      for(size_t k = 0; k < n; ++k)
        out[dest*n+k] = out[prev*n+k]*factor[input*n+k];
    };
    if constexpr(Hessian) {
      // Form the mixed blocks before scaling the previous gradients.
      auto block = [&](size_t i, size_t j) { return 1 + d + i + j*d; };
      for(size_t j = 0; j < offset; ++j)
        for(size_t i = 0; i < offset; ++i)
          multiply(block(i,j), block(i,j), 0);

      for(size_t j = 0; j < p; ++j) {
        for(size_t i = 0; i < offset; ++i) {
          auto const src = block(i,offset+j), dest = block(offset+j,i);
          multiply(src, 1+i, 1+j);
          std::copy_n(out+n*src, n, out+n*dest);
        }
        for(size_t i = 0; i < p; ++i)
          multiply(block(offset+i,offset+j), 0, 1+p+i+j*p);
      }
    }
    for(size_t j = 0; j < p; ++j)
      multiply(1+offset+j, 0, 1+j);
    for(size_t j = 0; j < offset; ++j)
      multiply(1+j, 1+j, 0);
    multiply(0, 0, 0);
    offset += p;
  });
}

template<class... Factors>
inline void likelihood_product<Factors...>::eval(
    double const *points, size_t n, double *out, simple_mem_stack<double> &mem) const {
  if(hessian) eval_product<true>(points, n, out, mem);
  else eval_product<false>(points, n, out, mem);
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
inline double likelihood_product<Factors...>::log_integrand_grad
  (double const *point, double * __restrict__ grad,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const grad_inner{mem.get(n_vars())};

  std::fill(grad, grad + n_vars(), 0);
  double out{};
  factors.each([&](integrand const &problem) {
    simple_mem_stack<double>::scope callback_memory(mem);
    out += problem.log_integrand_grad(point, grad_inner, mem);
    for(size_t i = 0; i < n_vars(); ++i)
      grad[i] += grad_inner[i];
  });
  return out;
}

template<class... Factors>
inline void likelihood_product<Factors...>::log_integrand_hess
  (double const *point, double *hess,
   simple_mem_stack<double> &mem) const {
  size_t const n_vars_sq{n_vars() * n_vars()};
  simple_mem_stack<double>::scope scratch(mem);
  double * const hess_inner{mem.get(n_vars_sq)};

  std::fill(hess, hess + n_vars_sq, 0);
  factors.each([&](integrand const &problem) {
    simple_mem_stack<double>::scope callback_memory(mem);
    problem.log_integrand_hess(point, hess_inner, mem);
    for(size_t i = 0; i < n_vars_sq; ++i)
      hess[i] += hess_inner[i];
  });
}

template<class... Factors>
inline void likelihood_product<Factors...>::post_process
(double *res, simple_mem_stack<double> &mem) const {
  if(hessian) return; // All Hessian blocks are complete at each point.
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
