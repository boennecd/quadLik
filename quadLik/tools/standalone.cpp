// SPDX-License-Identifier: Apache-2.0
#include <quadLik/core.h>
#include <cmath>

// f(u; b) = exp(b*u). A term with one parameter has three outputs.
struct exponential_factor final : quadLik::integrand {
  double b;
  explicit exponential_factor(double b)
    : integrand(quadLik::likelihood_outputs::value_gradient_hessian), b(b) {}
  size_t n_vars() const override { return 1; }
  size_t n_out() const override { return 3; }
  void eval_log(double const *x, size_t n, double *out,
            quadLik::simple_mem_stack<double> &) const override {
    for(size_t i = 0; i < n; ++i) {
      out[i] = b*x[i];
      out[i+n] = x[i];
      out[i+2*n] = 0;
    }
  }
};

int main() {
  using namespace quadLik;
  simple_mem_stack<double> mem;
  // The integrated product is exp((a+b)^2*S/2) for variance S.
  constexpr auto layout = likelihood_outputs::value_gradient_hessian;
  auto make_joint = [] {
    auto product = integrands::likelihood_product(layout, exponential_factor(.25), exponential_factor(.5));
    return gaussian::rescale_problem(arma::eye<arma::mat>(1,1), std::move(product), layout);
  };
  auto joint = make_joint();
  auto const actual = log_likelihood(gaussian::hermite{16}, joint, mem, 3);
  std::vector<double> const expected{0.28125, .75, .75, .28125,
                                    1, 1, .75, 1, 1, .75, .75, .75, 0};
  if(actual.size() != expected.size()) return 1;
  for(size_t i = 0; i < expected.size(); ++i)
    if(!(std::abs(actual[i] - expected[i]) < 1e-12)) return 1;

  // Fixed quadrature needs no mode callbacks.
  auto make_factor = [](std::vector<double> const &x) { return exponential_factor(x[0]); };
  auto integrate_at = [&](integrand const &f) { return integrate(gaussian::hermite{4}, f, mem); };
  if(!gaussian::check_parameter_derivatives(
       make_factor, integrate_at, layout, {.25}, mem).passed()) return 1;
  if(!gaussian::check_parameter_derivatives(
       make_factor, integrate_at, layout, {.25}, mem, {{-.5}, {.5}}).passed()) return 1;

  arma::mat const Z{{0.25, -0.125}, {-0.15, 0.075}};
  arma::mat const covariance{{1., 0.}, {0., 1.}};
  mixed_weibull_term<true> term(arma::vec{0.8, 1.1}, arma::vec{0, 1}, 1.2,
                            arma::vec{-0.2, 0.1}, std::cref(Z));
  gaussian::rescale_problem model(covariance, std::move(term));
  gaussian::adaptive_model adaptive(std::cref(model), mem);
  auto const grid = gaussian::make_genz_keister_grid(2, 16);
  // Keep the transformed coordinates and the contribution to the likelihood.
  auto check_points = [&](auto const &rule) {
    auto const n = n_points(rule, model.n_vars());
    std::vector<double> points(n * model.n_vars()), mass(n);
    auto result = integrate(rule, adaptive, mem, save_contributions(0, points, mass));
    auto saved = integrate_with_contributions(rule, adaptive, mem);
    if(saved.points.n_rows != n || saved.points.n_cols != model.n_vars() ||
       saved.mass.n_elem != n || saved.sums.n_elem != result.size() ||
       !std::equal(points.begin(), points.end(), saved.points.begin()) ||
       !std::equal(mass.begin(), mass.end(), saved.mass.begin()) ||
       !std::equal(result.begin(), result.end(), saved.sums.begin())) return false;
    double sum = 0;
    for(size_t i = 0; i < n; ++i) sum += mass[i];
    return std::abs(sum - result[0]) < 1e-12;
  };
  if(!check_points(grid) || !check_points(gaussian::hermite{8})) return 1;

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
