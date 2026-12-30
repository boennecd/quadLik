// SPDX-License-Identifier: Apache-2.0
// Standalone Linux benchmark. See benchmark/README.md for the linker flags.
#include <quadLik/core.h>
#include <omp.h>
#include <cstdio>

namespace {
struct counts {
  size_t objects = 0, aligned = 0, bytes = 0;
};
thread_local counts allocated;
}

extern "C" void *__real__Znwm(size_t);
extern "C" void *__wrap__Znwm(size_t bytes) {
  ++allocated.objects;
  allocated.bytes += bytes;
  return __real__Znwm(bytes);
}
extern "C" int __real_posix_memalign(void **, size_t, size_t);
extern "C" int __wrap_posix_memalign(void **ptr, size_t alignment, size_t bytes) {
  ++allocated.aligned;
  allocated.bytes += bytes;
  return __real_posix_memalign(ptr, alignment, bytes);
}

namespace {
using namespace quadLik;
using namespace quadLik::gaussian;
using integrands::likelihood_product;
using workspace = simple_mem_stack<double>;
constexpr auto full = likelihood_outputs::value_gradient_hessian;

// One Poisson count of one. Each factor uses one of two correlated effects.
template<int Tag>
struct poisson final : integrand {
  size_t j;
  double beta;
  poisson(size_t j, double beta): j(j), beta(beta) {}
  poisson(poisson &&) = default;
  poisson(poisson const &) = delete;
  size_t n_vars() const override { return 2; }
  size_t n_out() const override { return 3; }
  void eval(double const *x, size_t n, double *out, workspace &) const override {
    for(size_t i = 0; i < n; ++i) {
      double const eta = beta + x[i+j*n], mu = std::exp(eta);
      out[i] = std::exp(eta - mu);
      out[i+n] = out[i]*(1-mu);
      out[i+2*n] = out[i+n]*(1-mu) - mu*out[i];
    }
  }
  double log_integrand(double const *x, workspace &) const override {
    double const eta = beta + x[j];
    return eta - std::exp(eta);
  }
  double log_integrand_grad(double const *x, double *g, workspace &mem) const override {
    g[1-j] = 0;
    g[j] = 1 - std::exp(beta + x[j]);
    return log_integrand(x, mem);
  }
  void log_integrand_hess(double const *x, double *h, workspace &) const override {
    std::fill_n(h, 4, 0.);
    h[3*j] = -std::exp(beta + x[j]);
  }
};

template<class Run>
void measure(char const *name, int n, Run run) {
  run();
  #pragma omp barrier
  allocated = {};
  double const start = omp_get_wtime();
  for(int i = 0; i < n; ++i) run();
  #pragma omp barrier
  double const elapsed = omp_get_wtime() - start;
  // Each worker runs the same workload. Report the first worker's counts.
  if(!omp_get_thread_num())
    std::printf("%d %18s %9.1f %6.2f %6.2f %8.1f\n", omp_get_num_threads(), name,
                elapsed*1e9/n, double(allocated.objects)/n, double(allocated.aligned)/n,
                double(allocated.bytes)/n);
}

void run() {
  workspace mem;
  arma::mat S{{.5,.1},{.1,.4}};
#ifdef QUADLIK_BASELINE
  poisson<0> a(0,.1);
  poisson<1> b(1,-.2);
  auto product = [&] { return likelihood_product({&a,&b}, full); };
#else
  auto product = [] { return likelihood_product(full, poisson<0>(0,.1), poisson<1>(1,-.2)); };
  auto values = [] {
    std::vector<poisson<0>> v;
    v.reserve(2);
    v.emplace_back(0,.1);
    v.emplace_back(1,-.2);
    return likelihood_product(full, std::move(v));
  };
  auto pointers = [] {
    std::vector<std::unique_ptr<integrand>> v;
    v.reserve(2);
    v.emplace_back(std::make_unique<poisson<0>>(0,.1));
    v.emplace_back(std::make_unique<poisson<1>>(1,-.2));
    return likelihood_product(full, std::move(v));
  };
#endif
  auto observe = [](auto const &model) { asm volatile("" : : "g"(&model) : "memory"); };
  measure("product", 100000, [&] { observe(product()); });
#ifndef QUADLIK_BASELINE
  // Exceed Armadillo's inline capacity for every stored array. Moving the
  // completed model should transfer those buffers, including the Cholesky factor.
  arma::vec ones(32, arma::fill::ones);
  arma::mat design(32, 5, arma::fill::zeros);
  auto large = likelihood_product(
    expected_survival_term<>(ones, ones, design),
    mixed_mult_logit_term<>(design.t(), arma::uvec(32, arma::fill::zeros)),
    mixed_weibull_term<>(ones, ones, 1., ones, design.t()));
  rescale_problem model(arma::eye<arma::mat>(5,5), std::move(large));
  allocated = {};
  auto moved = std::move(model);
  observe(moved);
  if(allocated.objects || allocated.aligned) std::abort();

  // Construct a survival term over a caller's 32-row buffers, then transfer
  // the term into the covariance transform. Only the input policy differs.
  arma::vec offset(32, arma::fill::zeros);
  arma::mat Z(32, 2, arma::fill::value(.2));
  constexpr auto gradient = likelihood_outputs::value_gradient;
  measure("copy inputs", 10000, [&] {
    expected_survival_term<true> term(offset, ones, Z);
    observe(rescale_problem(S, std::move(term), gradient));
  });
  measure("borrow inputs", 10000, [&] {
    expected_survival_term<true> term(std::cref(offset), std::cref(ones), std::cref(Z));
    observe(rescale_problem(S, std::move(term), gradient));
  });

  measure("values", 100000, [&] { observe(values()); });
  measure("pointers", 100000, [&] { observe(pointers()); });
#endif
  measure("construct fixed", 10000, [&] {
    auto factors = product();
#ifdef QUADLIK_BASELINE
    observe(rescale_problem(S, factors, full));
#else
    observe(rescale_problem(S, std::move(factors), full));
#endif
  });
  measure("construct adaptive", 10000, [&] {
#ifdef QUADLIK_BASELINE
    auto factors = product();
    rescale_problem model(S, factors, full);
    observe(adaptive_problem(model, mem));
#else
    observe(adaptive_model(rescale_problem(S, product(), full), mem));
#endif
  });

#ifdef QUADLIK_BASELINE
  auto factors = product();
  rescale_problem fixed(S, factors, full);
  adaptive_problem adaptive(fixed, mem);
#else
  rescale_problem fixed(S, product(), full);
  adaptive_model adaptive(rescale_problem(S, product(), full), mem);
#endif
  std::array<double, 31> out;
  auto evaluate = [&](char const *name, integrand const &problem) {
    if(problem.n_out() != out.size()) std::abort();
    measure(name, 1000, [&] { integrate(out.data(), hermite{11}, problem, mem); });
    if(!omp_get_thread_num()) {
      for(double x : out) std::printf(" %a", x);
      std::puts("");
    }
  };
  evaluate("evaluate fixed", fixed);
  evaluate("evaluate adaptive", adaptive);
}
}

int main() {
  std::puts("workers stage ns/call/worker new aligned bytes");
  for(int workers : {1, 4}) {
    #pragma omp parallel num_threads(workers)
    run();
  }
}
