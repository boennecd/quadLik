// SPDX-License-Identifier: GPL-3.0-or-later
// Compile once per revision. Define RAW_FACTORS for the interface in 1790f5f.
#include <quadLik/core.h>
#include <chrono>
#include <iomanip>
#include <iostream>

using namespace quadLik;
constexpr auto full = likelihood_outputs::value_gradient_hessian;

// A Poisson observation with its own intercept and two shared random effects.
struct poisson final : integrand {
  double b, z1, z2, y;
  poisson(int j, double loading) :
#ifndef RAW_FACTORS
    integrand(full),
#endif
    b(.05*j-.3), z1(j ? .2 : loading), z2(.1*(j%3-1)), y(j%2) {}
  size_t n_vars() const override { return 2; }
  size_t n_out() const override { return 3; }
#ifdef RAW_FACTORS
  void eval(
#else
  void eval_log(
#endif
      double const *u, size_t n, double *out, simple_mem_stack<double> &) const override {
    for(size_t i = 0; i < n; ++i) {
      double const eta = b + z1*u[i] + z2*u[i+n];
      double const mu = std::exp(eta), log_value = y*eta - mu, s = y - mu;
#ifdef RAW_FACTORS
      out[i] = std::exp(log_value);
      out[i+n] = out[i]*s;
      out[i+2*n] = out[i]*(s*s-mu);
#else
      out[i] = log_value;
      out[i+n] = s;
      out[i+2*n] = -mu;
#endif
    }
  }
  double log_integrand(double const *u, simple_mem_stack<double> &) const override {
    double const eta = b + z1*u[0] + z2*u[1];
    return y*eta - std::exp(eta);
  }
#ifdef RAW_FACTORS
  double log_integrand_grad(
#else
  double log_integrand_grad_wrt_point(
#endif
      double const *u, double *g, simple_mem_stack<double> &) const override {
    double const eta = b + z1*u[0] + z2*u[1], mu = std::exp(eta);
    g[0] = z1*(y-mu);
    g[1] = z2*(y-mu);
    return y*eta - mu;
  }
#ifdef RAW_FACTORS
  void log_integrand_hess(
#else
  void log_integrand_hess_wrt_point(
#endif
      double const *u, double *h, simple_mem_stack<double> &) const override {
    double const m = -std::exp(b + z1*u[0] + z2*u[1]);
    h[0] = m*z1*z1;
    h[1] = h[2] = m*z1*z2;
    h[3] = m*z2*z2;
  }
};

int main() {
  using namespace quadLik::gaussian;
  simple_mem_stack<double> mem;
  std::cout << std::setprecision(17);
  for(double loading : {.2, 2.})
    for(bool adaptive : {false, true}) {
      std::vector<poisson> factors;
      for(int j = 0; j < 10; ++j) factors.emplace_back(j, loading);
#ifdef RAW_FACTORS
      std::vector<integrand const *> inputs;
      for(auto const &f : factors) inputs.push_back(&f);
      integrands::likelihood_product product(inputs, full);
#else
      integrands::likelihood_product product(full, std::move(factors));
#endif
      auto compute = [&]() {
        if(adaptive) {
#ifdef RAW_FACTORS
          adaptive_problem adapted(product, mem);
#else
          adaptive_model adapted(std::cref(product), mem);
#endif
          return log_likelihood(hermite{12}, adapted, mem, 10);
        }
        return log_likelihood(hermite{12}, product, mem, 10);
      };
      auto result = compute();
      double sum = 0.;
      constexpr int reps = 300;
      auto start = std::chrono::steady_clock::now();
      for(int i = 0; i < reps; ++i) sum += compute()[i%result.size()];
      auto elapsed = std::chrono::steady_clock::now() - start;
      if(!std::isfinite(sum)) return 1;
      std::cout << std::chrono::duration<double, std::micro>(elapsed).count()/reps;
      for(double x : result) std::cout << " " << x;
      std::cout << "\n";
    }
}
