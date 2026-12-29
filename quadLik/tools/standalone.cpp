// SPDX-License-Identifier: Apache-2.0
#include <quadLik/core.h>
#include <cmath>

// f(u; b) = 2 + b*u. A term with one parameter has three outputs.
struct linear_factor final : quadLik::integrand {
  double b;
  explicit linear_factor(double b): b(b) {}
  size_t n_vars() const override { return 1; }
  size_t n_out() const override { return 3; }
  void eval(double const *x, size_t n, double *out,
            quadLik::simple_mem_stack<double> &) const override {
    for(size_t i = 0; i < n; ++i) {
      out[i] = 2 + b*x[i];
      out[i+n] = x[i];
      out[i+2*n] = 0;
    }
  }
};

int main() {
  using namespace quadLik;
  simple_mem_stack<double> mem;
  // The integrated product is 4 + a*b*S for variance S.
  linear_factor first(.25), second(.5);
  constexpr auto layout = likelihood_outputs::value_gradient_hessian;
  integrands::likelihood_product product({&first, &second}, layout);
  gaussian::rescale_problem joint(arma::eye<arma::mat>(1,1), product, layout);
  auto const actual = integrate(gaussian::hermite{4}, joint, mem);
  std::vector<double> const expected{4.125, .5, .25, .125,
                                    0, 1, .5, 1, 0, .25, .5, .25, 0};
  if(actual.size() != expected.size()) return 1;
  for(size_t i = 0; i < expected.size(); ++i)
    if(!(std::abs(actual[i] - expected[i]) < 1e-12)) return 1;

  // Fixed quadrature needs only eval(). This factor has no log callbacks.
  auto make_factor = [](std::vector<double> const &x) { return linear_factor(x[0]); };
  auto integrate_at = [&](integrand const &f) { return integrate(gaussian::hermite{4}, f, mem); };
  if(!gaussian::check_parameter_derivatives(
       make_factor, integrate_at, layout, {.25}, mem).passed()) return 1;
  if(!gaussian::check_parameter_derivatives(
       make_factor, integrate_at, layout, {.25}, mem, {{-.5}, {.5}}).passed()) return 1;

  arma::mat const Z{{0.25, -0.125}, {-0.15, 0.075}};
  arma::mat const covariance{{1., 0.}, {0., 1.}};
  mixed_weibull_term<true> term(arma::vec{0.8, 1.1}, arma::vec{0, 1}, 1.2,
                            arma::vec{-0.2, 0.1}, Z);
  gaussian::rescale_problem model(covariance, term);
  gaussian::adaptive_problem adaptive(model, mem);
  auto const grid = gaussian::make_genz_keister_grid(2, 16);
  // Independent standard normals have E[X^2 Y^2] = 1.
  double moment = 0;
  auto accumulate = [&](gaussian::node_batch const &batch) {
    for(size_t i = 0; i < batch.n_points; ++i) {
      double const xy = batch.points[i] * batch.points[i + batch.n_points];
      moment += batch.weights[i] * xy * xy;
    }
  };
  gaussian::for_each_batch(grid, accumulate);
  if(!(std::abs(moment - 1.) < 1e-12)) return 1;
  moment = 0;
  gaussian::for_each_batch(gaussian::hermite{4}, 2, mem, accumulate);
  if(!(std::abs(moment - 1.) < 1e-12)) return 1;

  // The second column is -0.5 times the first. For v ~ N(0, 0.085),
  // integrate S(0.8 | log scale = -0.2 + v) * f(1.1 | log scale = 0.1 - v/2).
  for(integrand const *problem : {static_cast<integrand const *>(&model),
                                  static_cast<integrand const *>(&adaptive)}) {
    auto check = [&](auto const &rule) {
      auto const raw = integrate(rule, *problem, mem);
      double const value = raw[0];
      auto const result = log_likelihood(rule, *problem, mem, raw.size() - 1);
      return std::abs(value - 0.1493840364551639) < 1e-8 &&
        std::abs(result[0] - std::log(value)) < 1e-12 &&
        std::abs(result[1] - raw[1] / value) < 1e-12;
    };
    if(!check(grid) || !check(gaussian::hermite{24}) || !check(gaussian::hermite{65}))
      return 1;
  }
}
