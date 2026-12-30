#include <quadLik.h>
#include <testthat.h>

namespace {
using namespace quadLik;
using namespace quadLik::gaussian;
constexpr auto full = likelihood_outputs::value_gradient_hessian;
constexpr auto gradient = likelihood_outputs::value_gradient;

// f(u; b) = exp(b' u). Its marginal log likelihood is b' Sigma b / 2.
struct exponential : arma_integrand {
  arma::vec b;
  bool second;
  explicit exponential(arma::vec b, bool second = true) : b(b), second(second) {}
  size_t n_vars() const override { return b.n_elem; }
  size_t n_out() const override { return 1 + b.n_elem + (second ? b.n_elem*b.n_elem : 0); }
  arma::mat eval(arma::mat const &x, simple_mem_stack<double> &) const override {
    arma::mat y(x.n_rows, n_out());
    y.col(0) = arma::exp(x*b);
    for(size_t j=0; j<n_vars(); ++j) {
      y.col(1+j) = y.col(0) % x.col(j);
      if(second)
        for(size_t i=0; i<n_vars(); ++i)
          y.col(1+n_vars()+i+j*n_vars()) = y.col(1+j) % x.col(i);
    }
    return y;
  }
  double log_integrand(arma::vec const &u, simple_mem_stack<double> &) const override {
    return arma::dot(b, u);
  }
  log_integrand_gradient log_integrand_grad(
      arma::vec const &u, simple_mem_stack<double> &) const override {
    return {arma::dot(b, u), b};
  }
  arma::mat log_integrand_hess(arma::vec const &, simple_mem_stack<double> &) const override {
    return arma::zeros<arma::mat>(n_vars(), n_vars());
  }
};

struct move_only final : exponential {
  using exponential::exponential;
  move_only(move_only const &) = delete;
  move_only(move_only &&) = default;
};

// One parameter regardless of the dimension of u. The log curvature
// differs from that of the exponential factor and affects adaptation.
struct normal_kernel final : arma_integrand {
  double a;
  arma::vec w;
  bool second;
  normal_kernel(double a, arma::vec w, likelihood_outputs layout)
    : a(a), w(w), second(layout == full) {}
  size_t n_vars() const override { return w.n_elem; }
  size_t n_out() const override { return second ? 3 : 2; }
  arma::mat eval(arma::mat const &x, simple_mem_stack<double> &) const override {
    arma::vec r = x*w - a;
    arma::mat out(x.n_rows, n_out());
    out.col(0) = arma::exp(-.5 * arma::square(r));
    out.col(1) = out.col(0) % r;
    if(second) out.col(2) = out.col(0) % (arma::square(r) - 1.);
    return out;
  }
  double log_integrand(arma::vec const &u, simple_mem_stack<double> &) const override {
    double r = arma::dot(w, u) - a;
    return -.5*r*r;
  }
  log_integrand_gradient log_integrand_grad(
      arma::vec const &u, simple_mem_stack<double> &mem) const override {
    return {log_integrand(u, mem), (a - arma::dot(w, u))*w};
  }
  arma::mat log_integrand_hess(arma::vec const &, simple_mem_stack<double> &) const override {
    return -w*w.t();
  }
};
}

context("Joint likelihood derivatives") {
  test_that("products and covariance give every block in parameter order") {
    simple_mem_stack<double> mem;
    arma::mat S{{.8, .2}, {.2, .5}};
    exponential a({.1, -.2}), b({.2, .1});
    auto make = [] {
      arma::mat covariance{{.8, .2}, {.2, .5}};
      exponential first({.1, -.2});
      integrands::likelihood_product product(full, first, move_only({.2, .1}));
      first.b.zeros();
      return rescale_problem(covariance, std::move(product), full);
    };
    auto original = make();
    static_assert(!std::is_copy_constructible_v<decltype(original)>);
    auto model = std::move(original);
    auto adapt = [&] {
      simple_mem_stack<double> local;
      return adaptive_model(make(), local);
    };
    auto returned = adapt();
    auto adapted = std::move(returned);
    arma::vec t = a.b + b.b;
    arma::vec expected(57, arma::fill::zeros);
    expected[0] = arma::dot(t, S*t)/2;
    expected.subvec(1,2) = S*t;
    expected.subvec(3,4) = S*t;
    expected.subvec(5,7) = arma::vec{t[0]*t[0]/2, t[0]*t[1], t[1]*t[1]/2};
    arma::mat H(expected.memptr()+8, 7, 7, false);
    arma::mat cross{{t[0], t[1], 0.}, {0., t[0], t[1]}};
    for(size_t i : {0, 2}) {
      for(size_t j : {0, 2}) H.submat(i,j,i+1,j+1) = S;
      H.submat(i,4,i+1,6) = cross;
      H.submat(4,i,6,i+1) = cross.t();
    }
    auto verify = [&](integrand const &problem, auto rule) {
      auto actual = log_likelihood(rule, problem, mem, 7, 5);
      expect_true(arma::abs(arma::vec(actual) - expected).max() < 1e-10);
    };
    verify(model, hermite{12});
    verify(adapted, hermite{8});
    verify(model, genz_keister_cached{12});
    verify(adapted, genz_keister_cached{5});
  }

  test_that("the shifted model and built-in factors retain their inputs") {
    auto make = [] {
      // Moving an Armadillo view can retain its external buffer.
      double offset = .2;
      arma::vec eta(&offset, 1, false);
      arma::mat design(1, 1, arma::fill::value(.4));
      arma::uvec category{1};
      auto product = integrands::likelihood_product(
        expected_survival_term<>(eta, arma::vec{.7}, design),
        mixed_mult_logit_term<>(design, category));
      arma::vec mean{.3};
      rescale_shift_problem<false> model(arma::eye<arma::mat>(1,1), mean, std::move(product));
      offset = 0;
      design.zeros();
      category.zeros();
      mean.zeros();
      return model;
    };
    simple_mem_stack<double> mem;
    auto returned = make();
    auto shifted = std::move(returned);
    double point = .5, actual;
    shifted.eval(&point, 1, &actual, mem);
    double const expected = std::exp(-.7 * std::exp(.2 + .4*.8)) / (1. + std::exp(-.4 - .8));
    expect_true(std::abs(actual - expected) < 1e-14);

    auto adapt = [] {
      simple_mem_stack<double> local;
      return adaptive_problem(move_only({.3}), local);
    };
    auto adapted = adapt();
    auto moved = std::move(adapted);
    auto value = integrate(hermite{4}, moved, mem);
    expect_true(std::abs(value[0] - std::exp(.045)) < 1e-13);
    struct holder {
      exponential term{arma::vec{.3}};
      operator integrand const &() const { return term; }
    };
    using mode = adaptive_problem::mode_problem;
    using workspace = simple_mem_stack<double> &;
    static_assert(!std::is_constructible_v<mode, exponential&&, workspace>);
    static_assert(!std::is_constructible_v<mode, holder&&, workspace>);
    static_assert(!std::is_constructible_v<mode, holder const&&, workspace>);
    static_assert(std::is_constructible_v<mode, holder&, workspace>);
    static_assert(std::is_constructible_v<mode, holder const&, workspace>);
  }

  test_that("a vector can relocate models with move-only runtime factors") {
    simple_mem_stack<double> mem;
    arma::mat S(1, 1, arma::fill::ones);
    auto verify = [&](auto factors) {
      auto product = integrands::likelihood_product(full, std::move(factors));
      static_assert(std::is_move_assignable_v<decltype(product)>);
      rescale_problem model(S, std::move(product), full);
      static_assert(!std::is_copy_constructible_v<decltype(model)>);
      std::vector<decltype(model)> models;
      models.push_back(std::move(model));
      models.reserve(models.capacity() + 1);
      auto value = integrate(hermite{12}, models.front(), mem);
      expect_true(std::abs(value[0] - std::exp(.045)) < 1e-13);
    };
    std::vector<move_only> values;
    values.emplace_back(arma::vec{.3});
    verify(std::move(values));
    std::vector<std::unique_ptr<integrand>> pointers;
    pointers.push_back(std::make_unique<exponential>(arma::vec{.3}));
    verify(std::move(pointers));
  }

  test_that("moved wrappers read borrowed survival data and save the same contributions") {
    simple_mem_stack<double> mem;
    double offsets[]{.1, -.2};
    arma::vec eta(offsets, 2, false), weights{.3, .7};
    arma::mat design{{.4, .2}, {-.1, .3}}, S{{.8, .1}, {.1, .6}};
    expected_survival_term<true> term(std::cref(eta), std::cref(weights), std::cref(design));
    auto copy = term;
    // Change the data before adaptation to distinguish references from copies.
    offsets[0] += .2;
    weights[1] *= .5;
    design(0, 1) -= .1;
    auto integrate_term = [&](auto value) {
      rescale_problem scaled(S, std::move(value), gradient);
      adaptive_model adapted(std::move(scaled), mem);
      auto moved = std::move(adapted);
      return integrate_with_contributions(hermite{8}, moved, mem);
    };
    auto actual = integrate_term(std::move(copy));
    auto expected = integrate_term(expected_survival_term<true>(eta, weights, design));
    expect_true(arma::all(actual.sums == expected.sums));
    expect_true(arma::all(actual.mass == expected.mass));
    expect_true(arma::all(arma::vectorise(actual.points == expected.points)));
    arma::vec short_weights{1.};
    CATCH_REQUIRE_THROWS_AS(expected_survival_term<>(std::cref(eta), std::cref(short_weights),
                                                    std::cref(design)), std::invalid_argument);
  }

  test_that("each built-in input can be borrowed independently") {
    simple_mem_stack<double> mem;
    arma::mat eta{{.1, -.2}, {-.3, .2}}, Z{{.3, .4}, {.1, -.2}};
    arma::uvec category{1, 0};
    arma::vec time{.6, 1.2}, event{1., 0.}, offset{.1, -.1};
    mixed_mult_logit_term<true> logit(std::cref(eta), category);
    mixed_weibull_term<true> weibull(time, std::cref(event), 1.2, offset, std::cref(Z));
    auto model = integrands::likelihood_product(std::move(logit), std::move(weibull));
    eta(0, 1) += .4;
    Z(1, 0) -= .2;
    category.zeros();
    auto expected = integrands::likelihood_product(
      mixed_mult_logit_term<true>(eta, arma::uvec{1, 0}),
      mixed_weibull_term<true>(time, event, 1.2, offset, Z));
    auto compare = [&](integrand const &a, integrand const &b) {
      expect_true(integrate(hermite{8}, a, mem) == integrate(hermite{8}, b, mem));
      expect_true(check_adaptive_derivatives(a, {{.1, .2}, {-.1, .4}}, mem).passed());
    };
    compare(model, expected);
    arma::vec z{.3, -.4};
    mixed_weibull_term<true> scalar(.7, true, 1.2, .5, std::cref(z));
    z[0] = .2;
    compare(scalar, mixed_weibull_term<true>(.7, true, 1.2, .5, z));
    arma::uvec invalid{0, 3};
    CATCH_REQUIRE_THROWS_AS(mixed_mult_logit_term<>(std::cref(eta), std::cref(invalid)),
                            std::invalid_argument);
  }

  test_that("named copy-only factors go straight into their owners") {
    struct copy_only final : exponential {
      using exponential::exponential;
      copy_only(copy_only const &) = default;
      copy_only(copy_only &&) = delete;
      void operator&() const = delete;
    };
    simple_mem_stack<double> mem;
    arma::mat S(1, 1, arma::fill::ones);
    copy_only factor({.2}, false);
    integrands::likelihood_product product(factor, factor);
    integrands::likelihood_product copied(product);
    rescale_problem scaled(S, factor, gradient);
    rescale_shift_problem<false, copy_only> shifted(S, arma::vec{0.}, factor);
    adaptive_model adapted(factor, mem);
    factor.b[0] = .3;
    adaptive_problem borrowed(std::cref(factor), mem);
    auto value = [&](integrand const &problem) {
      return integrate(hermite{12}, problem, mem)[0];
    };
    expect_true(std::abs(value(copied) - std::exp(.08)) < 1e-13);
    for(auto model : std::array<integrand const *,3>{&scaled, &shifted, &adapted})
      expect_true(std::abs(value(*model) - std::exp(.02)) < 1e-13);
    expect_true(std::abs(value(borrowed) - std::exp(.045)) < 1e-13);
  }

  test_that("copies retain values and explicit references follow their factors") {
    simple_mem_stack<double> mem;
    exponential factor({.2}, false);
    auto copy = [&] {
      integrands::likelihood_product product(factor, factor);
      auto copied = product;
      return copied;
    }();
    integrands::likelihood_product borrowed(std::cref(factor), std::cref(factor));
    // A generic factory can pass a reference type as a template argument.
    // The members must still own the factors unless we use std::cref.
    using input = exponential const &;
    arma::mat S(1, 1, arma::fill::ones);
    integrands::likelihood_product<input, input> pair(factor, factor);
    rescale_problem<input> fixed(S, factor);
    rescale_shift_problem<false, input> shifted(S, arma::vec{0.}, factor);
    adaptive_model<input> adapted(factor, mem);
    factor.b[0] = .3;
    auto result = [&](integrand const &problem) {
      return integrate(hermite{12}, problem, mem)[0];
    };
    expect_true(std::abs(result(copy) - std::exp(.08)) < 1e-13);
    expect_true(std::abs(result(pair) - std::exp(.08)) < 1e-13);
    for(integrand const *model : std::array<integrand const *,3>{&fixed, &shifted, &adapted})
      expect_true(std::abs(result(*model) - std::exp(.02)) < 1e-13);
    expect_true(std::abs(result(borrowed) - std::exp(.18)) < 1e-13);
    std::vector<std::unique_ptr<integrand>> missing(1);
    CATCH_REQUIRE_THROWS_AS(integrands::likelihood_product(std::move(missing)),
                            std::invalid_argument);
  }

  test_that("S31 precedes S22 in the joint gradient and mixed Hessian") {
    simple_mem_stack<double> mem;
    exponential term({.2, -.3, .4});
    arma::mat S = arma::eye<arma::mat>(3,3);
    rescale_problem model(S, term, full);
    auto result = log_likelihood(hermite{12}, model, mem, 9);
    // b1*b3 and b2^2/2 have distinct values and derivatives in b.
    expect_true(std::abs(result[6] - .08) < 1e-11);
    expect_true(std::abs(result[7] - .045) < 1e-11);
    arma::mat H(result.data()+10, 9, 9, false);
    arma::mat expected{{.4, 0.}, {0., -.3}, {.2, 0.}};
    expect_true(arma::abs(H.submat(0,5,2,6) - expected).max() < 1e-11);
    expect_true(arma::abs(H.submat(5,0,6,2) - expected.t()).max() < 1e-11);
  }

  test_that("the full product and covariance pass the joint derivative checker") {
    simple_mem_stack<double> mem;
    arma::mat const S{{.8, .2}, {.2, .5}};
    auto make = [&](std::vector<double> const &x) {
      return rescale_problem(arma::mat{{x[4],x[5]}, {x[5],x[6]}},
        integrands::likelihood_product(full, exponential({x[0],x[1]}),
                                       move_only({x[2],x[3]})), full, S);
    };
    auto integrate_at = [&](integrand const &problem) {
      adaptive_model adapted(std::cref(problem), mem);
      return integrate(hermite{8}, adapted, mem);
    };
    // Keep the reference S fixed. Perturb T11, T21 (= T12) and T22
    // along with both factors' coefficients, before and after integration.
    auto check = [&](arma::mat const &T) {
      std::vector<double> theta{.2, -.3, -.1, .2, T(0,0), T(1,0), T(1,1)};
      std::vector<std::vector<double>> points{{0.,0.}, {.5,-.4}, {.1,.2}, {-.4,.2}};
      expect_true(check_adaptive_derivatives(make(theta), points, mem).passed());
      auto result = check_parameter_derivatives(make, integrate_at, full, theta, mem, points);
      expect_true(result.passed());
    };
    check(S);
    // Exercise the density ratio with different variances and covariance.
    check(arma::mat{{.6, -.1}, {-.1, .9}});
  }

  test_that("one- and two-parameter factors agree across layouts in either order") {
    auto product = [](std::vector<double> const &x, bool reverse, likelihood_outputs layout) {
      std::vector<std::unique_ptr<integrand>> factors;
      factors.emplace_back(std::make_unique<normal_kernel>(
        x[reverse ? 2 : 0], arma::vec{.4, -.25}, layout));
      factors.emplace_back(std::make_unique<exponential>(
        arma::vec{x[reverse ? 0 : 1], x[reverse ? 1 : 2]}, layout == full));
      if(reverse) std::swap(factors[0], factors[1]);
      return integrands::likelihood_product(layout, std::move(factors));
    };
    simple_mem_stack<double> mem;
    auto integrate_at = [&](integrand const &problem) {
      adaptive_model adapted(std::cref(problem), mem);
      return integrate(hermite{8}, adapted, mem);
    };
    for(bool reverse : {false, true}) {
      std::vector<double> theta{.35, -.2, .15, .8, -.1, .6};
      if(reverse) std::rotate(theta.begin(), theta.begin()+1, theta.begin()+3);
      auto make_model = [&](std::vector<double> const &x, likelihood_outputs layout) {
        return rescale_problem(arma::mat{{x[3],x[4]}, {x[4],x[5]}},
                               product(x, reverse, layout), layout);
      };
      // Check the raw factors at several nodes in a single batch.
      arma::mat points{{0.,0.}, {.5,-.4}, {-.3,.2}};
      auto g = quadLik::eval(product(theta, reverse, gradient), points, mem);
      auto h = quadLik::eval(product(theta, reverse, full), points, mem);
      expect_true(g.n_cols == 4);
      expect_true(h.n_cols == 13);
      expect_true(std::equal(g.begin(), g.end(), h.begin()));
      auto grad = integrate_at(make_model(theta, gradient));
      auto joint = integrate_at(make_model(theta, full));
      expect_true(grad.size() == 7);
      expect_true(joint.size() == 43);
      for(size_t j=0; j<grad.size(); ++j)
        expect_true(std::abs(grad[j] - joint[j]) < 1e-12);

      // Rebuild the ordinary covariance transform at each perturbation.
      for(auto layout : {gradient, full}) {
        auto make = [&](std::vector<double> const &x) { return make_model(x, layout); };
        expect_true(check_adaptive_derivatives(make(theta), {{0.,0.}, {.5,-.4}}, mem).passed());
        expect_true(check_parameter_derivatives(make, integrate_at, layout, theta, mem).passed());
      }
    }
  }

  test_that("one conditional parameter works with one or two random effects") {
    simple_mem_stack<double> mem;
    auto integrate_at = [&](integrand const &p) { return integrate(hermite{16}, p, mem); };
    for(auto layout : {gradient, full}) {
      auto make = [&](std::vector<double> const &x) {
        auto S = x.size() == 2 ? arma::mat(1,1,arma::fill::value(x[1])) :
                                 arma::mat{{x[1],x[2]}, {x[2],x[3]}};
        normal_kernel term(x[0], x.size() == 2 ? arma::vec{.4} : arma::vec{.4, -.25}, layout);
        return rescale_problem(S, std::move(term), layout);
      };
      expect_true(check_parameter_derivatives(make, integrate_at, layout, {.3,.8}, mem).passed());
      expect_true(check_parameter_derivatives(make, integrate_at, layout, {.3,.8,.2,.6}, mem).passed());
    }
  }

  test_that("logit times Weibull supplies the joint gradient including variance") {
    simple_mem_stack<double> mem;
    constexpr auto layout = likelihood_outputs::value_gradient;
    arma::mat const S(1, 1, arma::fill::value(.4));
    // Logit offset, Weibull offset, shape, loading and shared variance.
    std::vector<double> theta{.3, -.2, 1.2, .25, .4};
    auto make = [&](std::vector<double> const &x) {
      auto product = integrands::likelihood_product(
        mixed_mult_logit_term<true>(arma::mat(1, 1, arma::fill::value(x[0])), arma::uvec{1}),
        mixed_weibull_term<true>(.8, true, x[2], x[1], arma::vec{x[3]}));
      return rescale_problem(arma::mat(1, 1, arma::fill::value(x[4])),
                             std::move(product), layout, S);
    };
    auto integrate_at = [&](integrand const &problem) {
      adaptive_model adapted(std::cref(problem), mem);
      return integrate(hermite{24}, adapted, mem);
    };
    std::vector<std::vector<double>> points{{0.}, {-.4}, {.7}};
    expect_true(check_adaptive_derivatives(make(theta), points, mem).passed());
    auto result = check_parameter_derivatives(make, integrate_at, layout, theta, mem, points);
    expect_true(result.passed());
  }

  test_that("three factors include mixed derivatives even at a zero") {
    struct linear final : integrand {
      double value;
      bool second;
      linear(double x, bool second): value(x), second(second) {}
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return second ? 3 : 2; }
      void eval(double const *, size_t n, double *out, simple_mem_stack<double> &) const override {
        std::fill_n(out, n, value);
        std::fill_n(out+n, n, 1.);
        if(second) std::fill_n(out+2*n, n, 0.);
      }
    };
    simple_mem_stack<double> mem;
    auto evaluate = [&](double x, double y, likelihood_outputs layout) {
      linear f(x, layout == full), g(y, layout == full), h(3., layout == full);
      integrands::likelihood_product product(layout, f, g, h);
      std::vector<double> raw(product.n_out());
      double point = 0.;
      product.eval(&point, 1, raw.data(), mem);
      return raw;
    };
    std::vector<double> const expected{0., 0.,6.,0., 0.,3.,0., 3.,0.,2., 0.,2.,0.};
    expect_true(evaluate(2., 0., full) == expected);
    for(auto layout : {gradient, full}) {
      auto zero = evaluate(2., 0., layout);
      expect_true(std::equal(expected.begin(), expected.begin()+4, zero.begin()));
      // The product underflows, but two gradient entries are representable.
      double const tiny = 1e-200;
      auto small = evaluate(tiny, tiny, layout);
      expect_true(small[0] == 0.);
      expect_true(small[1] == 3*tiny);
      expect_true(small[2] == 3*tiny);
    }
  }

  test_that("opposite factor scales preserve all three log scores") {
    // At u = 1 each factor exp(b*u) has score one. Multiplying the last
    // two factors first would overflow or underflow for these coefficients.
    simple_mem_stack<double> mem;
    for(double b : {-460., 460.}) {
      for(auto layout : {gradient, full}) {
        exponential first({-b}, layout == full), other({b}, layout == full);
        integrands::likelihood_product product(layout, first, other, other);
        std::vector<double> raw(product.n_out());
        double point = 1.;
        product.eval(&point, 1, raw.data(), mem);
        expect_true(std::abs(raw[0] / std::exp(b) - 1.) < 1e-13);
        for(size_t j = 1; j <= 3; ++j)
          expect_true(raw[j] == raw[0]);
      }
    }
  }

  test_that("three exponential factors give every gradient and Hessian entry") {
    // exp(b*u) twice and exp(-b*u) once give exp(b*u).
    simple_mem_stack<double> mem;
    double const b = .25;
    arma::mat const points = arma::vec{4., 0., -5.};
    for(auto layout : {gradient, full}) {
      exponential a({b}, layout == full), c({-b}, layout == full);
      integrands::likelihood_product product(layout, std::vector<exponential>{a, a, c});
      auto raw = quadLik::eval(product, points, mem);
      for(size_t i = 0; i < points.n_rows; ++i) {
        double const u = points[i], value = std::exp(b*u);
        for(size_t j = 0; j < raw.n_cols; ++j) {
          double const expected = j == 0 ? 1. : j <= 3 ? u : u*u;
          expect_true(std::abs(raw(i,j)/value - expected) < 1e-12);
        }
      }
    }
  }

  test_that("gradient and Hessian layouts use the same unique covariance entries") {
    exponential term({.2, -.15}, false);
    arma::mat const S{{.7, -.1}, {-.1, .6}};
    rescale_problem model(S, term, likelihood_outputs::value_gradient);
    simple_mem_stack<double> mem;
    auto grad = integrate(hermite{12}, model, mem);
    exponential with_hessian({.2, -.15});
    auto joint = integrate(hermite{12}, rescale_problem(S, with_hessian, full), mem);
    expect_true(model.n_parameters() == 5);
    expect_true(grad.size() == 6);
    for(size_t i=0; i<6; ++i) expect_true(std::abs(grad[i]-joint[i]) < 1e-13);
    auto fixed = integrate(hermite{12}, rescale_problem(S, term), mem);
    expect_true(fixed.size() == 3);
    for(size_t i=0; i<3; ++i) expect_true(std::abs(fixed[i]-grad[i]) < 1e-13);
    exponential invalid({.1}, false);
    CATCH_REQUIRE_THROWS_AS(integrands::likelihood_product(full, invalid), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(rescale_problem(S, invalid, full), std::invalid_argument);
    arma::mat bad = S; bad(0,1) = .2;
    CATCH_REQUIRE_THROWS_AS(rescale_problem(bad, term, full), std::invalid_argument);
  }
}
