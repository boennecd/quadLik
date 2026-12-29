// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_QUADRATURE_IMPL_H
#define QUADLIK_DETAIL_QUADRATURE_IMPL_H


namespace quadLik::integrands {

inline likelihood_product::likelihood_product
  (std::vector<integrand const *> const &factors, likelihood_outputs layout):
  problems{factors}, hessian(layout == likelihood_outputs::value_gradient_hessian) {
  size_t parameters = 0;
  for(auto p : problems) {
    if(!p) throw std::invalid_argument("Null likelihood factor");
    if(n_outs.empty()) v_n_vars = p->n_vars();
    if(p->n_vars() != v_n_vars)
      throw std::invalid_argument("All factors must have the same dimension");
    auto const width = p->n_out();
    parameters += likelihood_detail::parameter_count(width, layout);
    v_n_out = likelihood_detail::output_count(parameters, layout);
    n_outs.push_back(width);
  }
}

// Accumulate both layouts in factor order. Dividing by a factor or
// multiplying the trailing factors first can lose representable gradients.
template<bool Hessian>
inline void likelihood_product::eval_product(
    double const *points, size_t n, double *out, simple_mem_stack<double> &mem) const {
  constexpr auto layout = Hessian ? likelihood_outputs::value_gradient_hessian :
                                    likelihood_outputs::value_gradient;
  auto const d = likelihood_detail::parameter_count(v_n_out, layout);
  std::fill_n(out, n, 1.);
  if(problems.empty() || !n) return;
  simple_mem_stack<double>::scope scratch(mem);
  auto const max_width = *std::max_element(n_outs.begin(), n_outs.end());
  auto const factor = mem.get(n * max_width);

  // For A(a) B(b) C, a mixed Hessian entry is A'(a) B'(b) C.
  // A diagonal entry is A''(a) B(b) C. Thus at most two factors
  // contribute derivatives. Bound each derivative by 2^(+/-255)
  // and the remaining product by 2^(+/-512), since 2*255 + 512 = 1022.
  // Outside these bounds, track a separate binary exponent per output.
  auto const m = problems.size();
  double lower = 1., upper = 1.;
  auto needs_scaling = [&](size_t width) {
    double lo = 1., hi = 1.;
    for(size_t k = 0; k < n; ++k) {
      double const x = std::abs(factor[k]);
      if(x != 0.) lo = std::min(lo, x);
      hi = std::max(hi, x);
    }
    if(lo < 0x1p-512 || hi > 0x1p512) return true;
    lower *= lo;
    upper *= hi;
    return lower < 0x1p-512 || upper > 0x1p512 ||
      std::any_of(factor+n, factor+n*width, [](double x) {
        return std::abs(x) > 0x1p255 || (x != 0. && std::abs(x) < 0x1p-255);
      });
  };
  double *powers = nullptr;
  size_t offset = 0;
  for(size_t f = 0; f < m; ++f) {
    auto const p = likelihood_detail::parameter_count(n_outs[f], layout);
    {
      simple_mem_stack<double>::scope callback(mem);
      problems[f]->eval(points, n, factor, mem);
    }
    if(!powers && m > 2 && f+1 < m && needs_scaling(n_outs[f])) {
      powers = mem.get(n*v_n_out);
      std::fill_n(powers, n*v_n_out, 0.);
    }

    // Each new column is one previous column times one factor column.
    auto multiply = [&](size_t dest, size_t prev, size_t input) {
      dest *= n;
      prev *= n;
      input *= n;
      if(!powers) {
        for(size_t k = 0; k < n; ++k)
          out[dest+k] = out[prev+k]*factor[input+k];
      } else {
        for(size_t k = 0; k < n; ++k) {
          int a = 0, b = 0;
          out[dest+k] = std::frexp(out[prev+k], &a)*std::frexp(factor[input+k], &b);
          powers[dest+k] = powers[prev+k] + a + b;
        }
      }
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
          if(powers) std::copy_n(powers+n*src, n, powers+n*dest);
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
  }
  // A nonzero product of two frexp fractions is in [0.25, 1) in magnitude.
  // Exponents beyond these limits already imply underflow or overflow.
  if(powers)
    for(size_t k = 0; k < n*v_n_out; ++k)
      out[k] = std::ldexp(out[k], static_cast<int>(std::clamp(powers[k], -2048., 2048.)));
}

inline void likelihood_product::eval(
    double const *points, size_t n, double *out, simple_mem_stack<double> &mem) const {
  if(hessian) eval_product<true>(points, n, out, mem);
  else eval_product<false>(points, n, out, mem);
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

inline double likelihood_product::log_integrand_grad
  (double const *point, double * __restrict__ grad,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const grad_inner{mem.get(n_vars())};


  std::fill(grad, grad + n_vars(), 0);
  double out{};
  for(auto p : problems){
    simple_mem_stack<double>::scope callback_memory(mem);
    out += p->log_integrand_grad(point, grad_inner, mem);
    for(size_t i = 0; i < n_vars(); ++i)
      grad[i] += grad_inner[i];
  }
  return out;
}

inline void likelihood_product::log_integrand_hess
  (double const *point, double *hess,
   simple_mem_stack<double> &mem) const {
  size_t const n_vars_sq{n_vars() * n_vars()};
  simple_mem_stack<double>::scope scratch(mem);
  double * const hess_inner{mem.get(n_vars_sq)};


  std::fill(hess, hess + n_vars_sq, 0);
  for(auto p : problems){
    simple_mem_stack<double>::scope callback_memory(mem);
    p->log_integrand_hess(point, hess_inner, mem);
    for(size_t i = 0; i < n_vars_sq; ++i)
      hess[i] += hess_inner[i];
  }
}

inline void likelihood_product::post_process
(double *res, simple_mem_stack<double> &mem) const {
  if(hessian) return; // All Hessian blocks are complete at each point.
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
