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
  explicit exponential(arma::vec b, bool second = true)
    : arma_integrand(second ? full : gradient), b(b), second(second) {}
  size_t n_vars() const override { return b.n_elem; }
  size_t n_out() const override { return 1 + b.n_elem + (second ? b.n_elem*b.n_elem : 0); }
  arma::mat eval_log(arma::mat const &x, simple_mem_stack<double> &) const override {
    arma::mat y(x.n_rows, n_out(), arma::fill::zeros);
    y.col(0) = x*b;
    y.cols(1, n_vars()) = x;
    return y;
  }
  double log_integrand(arma::vec const &u, simple_mem_stack<double> &) const override {
    return arma::dot(b, u);
  }
  log_integrand_gradient log_integrand_grad_wrt_point(
      arma::vec const &u, simple_mem_stack<double> &) const override {
    return {arma::dot(b, u), b};
  }
  arma::mat log_integrand_hess_wrt_point(arma::vec const &, simple_mem_stack<double> &) const override {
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
    : arma_integrand(layout), a(a), w(w), second(layout == full) {}
  size_t n_vars() const override { return w.n_elem; }
  size_t n_out() const override { return second ? 3 : 2; }
  arma::mat eval_log(arma::mat const &x, simple_mem_stack<double> &) const override {
    arma::vec r = x*w - a;
    arma::mat out(x.n_rows, n_out());
    out.col(0) = -.5 * arma::square(r);
    out.col(1) = r;
    if(second) out.col(2).fill(-1.);
    return out;
  }
  double log_integrand(arma::vec const &u, simple_mem_stack<double> &) const override {
    double r = arma::dot(w, u) - a;
    return -.5*r*r;
  }
  log_integrand_gradient log_integrand_grad_wrt_point(
      arma::vec const &u, simple_mem_stack<double> &mem) const override {
    return {log_integrand(u, mem), (a - arma::dot(w, u))*w};
  }
  arma::mat log_integrand_hess_wrt_point(arma::vec const &, simple_mem_stack<double> &) const override {
    return -w*w.t();
  }
};
}

context("Joint likelihood derivatives") {
  test_that("adaptive options control the mode search for each model") {
    simple_mem_stack<double> mem;
    exponential term({.5});
    adaptive_model defaults(term, mem);
    adaptive_options options;
    adaptive_model explicit_defaults(std::cref(term), mem, options);
    options.max_it = 0;
    adaptive_model limited(term, mem, options);

    // One node is at the mode after adaptation and at zero on fallback.
    auto value = [&](integrand const &problem) {
      return integrate(hermite{1}, problem, mem)[0];
    };
    expect_true(std::abs(value(defaults) - std::exp(.125)) < 1e-12);
    expect_true(value(explicit_defaults) == value(defaults));
    expect_true(value(limited) == value(term));
  }

  test_that("reusing a transform preserves model ownership and explicit borrowing") {
    simple_mem_stack<double> mem;
    exponential term({.2}, false);
    auto make = [&] {
      adaptive_transform fitted(term, mem);
      return adaptive_model(move_only({.2}, false), fitted);
    };
    auto returned = make();
    auto moved = std::move(returned);
    adaptive_model owned(term, moved.transform());
    adaptive_model borrowed(std::cref(term), moved.transform());
    term.b[0] = .3;
    auto value = [&](integrand const &model) {
      return integrate(hermite{12}, model, mem)[0];
    };
    expect_true(std::abs(value(moved) - std::exp(.02)) < 1e-13);
    expect_true(std::abs(value(owned) - std::exp(.02)) < 1e-13);
    expect_true(std::abs(value(borrowed) - std::exp(.045)) < 1e-13);
  }

  test_that("temporary wrappers return owned transforms and transfer large factors") {
    constexpr size_t d = 17;
    exponential term(arma::zeros<arma::vec>(d));
    adaptive_transform map(term.b, arma::eye(d, d));
    auto const *factor = map.lower_factor().memptr();
    adaptive_model owned(std::cref(term), std::move(map));
    expect_true(owned.transform().lower_factor().memptr() == factor);

    using wrapper = decltype(owned);
    static_assert(std::is_same_v<decltype(std::move(owned).transform()), adaptive_transform>);
    static_assert(std::is_same_v<decltype(std::declval<wrapper const &&>().transform()),
                                 adaptive_transform>);
    auto const &saved = std::move(owned).transform();
    expect_true(saved.lower_factor().memptr() == factor);
    auto const &copy = adaptive_model(term, std::cref(saved)).transform();
    expect_true(copy.lower_factor().memptr() != factor);
    expect_true(arma::approx_equal(copy.lower_factor(), arma::eye(d, d), "absdiff", 0.));
    expect_true(arma::approx_equal(saved.lower_factor(), arma::eye(d, d), "absdiff", 0.));
  }

  test_that("models can borrow a complete transform independently of the integrand") {
    simple_mem_stack<double> mem;
    exponential value({.5}, false), second({.5});
    adaptive_model objective(std::cref(value), mem);
    auto const &map = objective.transform();
    adaptive_model owned(second, map);
    adaptive_model reused(std::cref(second), std::cref(map));
    adaptive_model moved(move_only({.5}, true), std::cref(map));
    expect_true(&owned.transform() != &map);
    expect_true(&reused.transform() == &map);
    expect_true(&moved.transform() == &map);
    auto const expected = log_likelihood(hermite{7}, owned, mem, 1);
    expect_true(log_likelihood(hermite{7}, reused, mem, 1) == expected);
    expect_true(log_likelihood(hermite{7}, moved, mem, 1) == expected);
    std::vector<double> out(reused.n_out());
    log_likelihood(out.data(), hermite{7}, reused, mem, 1, 3);
    auto const split = log_likelihood(hermite{7}, owned, mem, 1, 3);
    expect_true(out == split);
    log_likelihood(out.data(), genz_keister_cached{5}, reused, mem, 1);
    auto const sparse = log_likelihood(genz_keister_cached{5}, owned, mem, 1);
    expect_true(out == sparse);
    CATCH_REQUIRE_THROWS_AS(log_likelihood(nullptr, hermite{7}, reused, mem, 1),
                            std::invalid_argument);
    exponential other({.1, .2});
    CATCH_REQUIRE_THROWS_AS(adaptive_model(other, std::cref(map)), std::invalid_argument);
  }

  test_that("the constructor selects the callback independently of the result scale") {
    struct both final : integrand {
      mutable bool raw_called = false, log_called = false;
      explicit both(std::optional<likelihood_outputs> layout) : integrand(layout) {}
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 1; }
      void eval(double const *, size_t n, double *out, simple_mem_stack<double> &) const override {
        raw_called = true;
        std::fill_n(out, n, 2.);
      }
      void eval_log(double const *, size_t n, double *out, simple_mem_stack<double> &) const override {
        log_called = true;
        std::fill_n(out, n, std::log(2.));
      }
    };
    simple_mem_stack<double> mem;
    for(bool use_log : {false, true}) {
      both term(use_log ? std::optional{gradient} : std::nullopt);
      expect_true(std::abs(integrate(hermite{3}, term, mem)[0] - 2.) < 1e-14);
      expect_true(std::abs(log_likelihood(hermite{3}, term, mem, 1)[0] - std::log(2.)) < 1e-14);
      expect_true(term.log_called == use_log);
      expect_true(term.raw_called != use_log);
    }
  }

  test_that("saved log batches give raw masses and scores at transformed points") {
    simple_mem_stack<double> mem;
    arma::mat S{{.8, .2}, {.2, .5}};
    exponential term({.7, -.4});
    rescale_problem scaled(S, term, full);
    adaptive_model adapted(scaled, mem);
    auto check = [&](auto rule, integrand const &problem) {
      auto value = integrate_with_contributions(rule, problem, mem, 0, 5);
      auto score = integrate_with_contributions(rule, problem, mem, 1, 5);
      auto raw = integrate(rule, problem, mem, 5);
      expect_true(arma::abs(value.sums - arma::vec(raw)).max() < 1e-14);
      expect_true(std::abs(arma::accu(value.mass) - raw[0]) < 1e-12);
      expect_true(std::abs(arma::accu(score.mass) - raw[1]) < 1e-12);
      // The first log score is the first coordinate in the original model.
      expect_true(arma::abs(score.mass - value.points.col(0) % value.mass).max() < 1e-12);
    };
    check(hermite{7}, scaled);
    check(genz_keister_cached{7}, scaled);
    check(genz_keister{7}, adapted);
    adaptive_model const reused(scaled, adapted.transform());
    check(hermite{7}, reused);
    check(genz_keister_cached{7}, reused);
  }

  test_that("an initial zero batch keeps its saved coordinates and mass") {
    struct zero_at_origin final : arma_integrand {
      zero_at_origin() : arma_integrand(gradient) {}
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 1; }
      arma::mat eval_log(arma::mat const &x, simple_mem_stack<double> &) const override {
        return arma::log(arma::square(x));
      }
    };
    simple_mem_stack<double> mem;
    auto saved = integrate_with_contributions(genz_keister{2}, zero_at_origin{}, mem, 0, 1);
    expect_true(saved.points[0] == 0.);
    expect_true(saved.mass[0] == 0.);
    expect_true(std::abs(arma::accu(saved.mass) - 1.) < 1e-12);
    auto log = log_likelihood(genz_keister{2}, zero_at_origin{}, mem, 1, 1);
    expect_true(std::abs(log[0]) < 1e-12);
  }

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

  test_that("the scaled model and built-in factors retain their inputs") {
    auto make = [] {
      // Moving an Armadillo view can retain its external buffer.
      double offset = .2;
      arma::vec eta(&offset, 1, false);
      arma::mat design(1, 1, arma::fill::value(.4));
      arma::uvec category{1};
      auto product = integrands::likelihood_product(
        expected_survival_term<>(eta, arma::vec{.7}, design),
        mixed_mult_logit_term<>(design, category));
      rescale_problem model(arma::eye<arma::mat>(1,1), std::move(product));
      offset = 0;
      design.zeros();
      category.zeros();
      return model;
    };
    simple_mem_stack<double> mem;
    auto returned = make();
    auto scaled = std::move(returned);
    double point = .8, actual;
    scaled.eval(&point, 1, &actual, mem);
    double const expected = std::exp(-.7 * std::exp(.2 + .4*.8)) / (1. + std::exp(-.4 - .8));
    expect_true(std::abs(actual - expected) < 1e-14);

    auto adapt = [] {
      simple_mem_stack<double> local;
      return adaptive_model(move_only({.3}), local);
    };
    auto adapted = adapt();
    auto moved = std::move(adapted);
    auto value = integrate(hermite{4}, moved, mem);
    expect_true(std::abs(value[0] - std::exp(.045)) < 1e-13);
    struct holder {
      exponential term{arma::vec{.3}};
      operator integrand const &() const { return term; }
    };
    using mode = mode_problem;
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
    auto mixed = [] {
      copy_only first({.2}, false);
      integrands::likelihood_product pair(first, move_only({.2}, false));
      return pair;
    }();
    rescale_problem moved(S, std::move(mixed), gradient);
    rescale_problem scaled(S, factor, gradient);
    adaptive_model adapted(factor, mem);
    factor.b[0] = .3;
    adaptive_model borrowed(std::cref(factor), mem);
    auto value = [&](integrand const &problem) {
      return integrate(hermite{12}, problem, mem)[0];
    };
    expect_true(std::abs(value(copied) - std::exp(.08)) < 1e-13);
    expect_true(std::abs(value(moved) - std::exp(.08)) < 1e-13);
    for(auto model : std::array<integrand const *,2>{&scaled, &adapted})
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
    adaptive_model<input> adapted(factor, mem);
    factor.b[0] = .3;
    auto result = [&](integrand const &problem) {
      return integrate(hermite{12}, problem, mem)[0];
    };
    expect_true(std::abs(result(copy) - std::exp(.08)) < 1e-13);
    expect_true(std::abs(result(pair) - std::exp(.08)) < 1e-13);
    for(integrand const *model : std::array<integrand const *,2>{&fixed, &adapted})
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

  test_that("genuine zeros with nonzero derivatives use ordinary evaluation") {
    struct linear final : integrand {
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 2; }
      void eval(double const *x, size_t n, double *out, simple_mem_stack<double> &) const override {
        std::copy_n(x, n, out);
        std::fill_n(out+n, n, 1.);
      }
    } term;
    simple_mem_stack<double> mem;
    auto raw = integrate(hermite{3}, term, mem);
    expect_true(std::abs(raw[0]) < 1e-15);
    expect_true(std::abs(raw[1]-1.) < 1e-15);
    CATCH_REQUIRE_THROWS_AS(integrands::likelihood_product(term), std::invalid_argument);
  }

  test_that("saved masses stay on the raw scale across widely separated log values") {
    struct tail final : integrand {
      tail() : integrand(full) {}
      size_t n_vars() const override { return 2; }
      size_t n_out() const override { return 3; }
      void eval_log(double const *x, size_t n, double *out, simple_mem_stack<double> &) const override {
        for(size_t k = 0; k < n; ++k) {
          out[k] = x[k] < 0 ? -700. : 700.;
          out[k+n] = x[k] < 0 ? 2. : 0.;
          out[k+2*n] = 0.;
        }
      }
    } term;
    simple_mem_stack<double> mem;
    // Keep the small raw derivatives even though exp(-700 - 700) is zero.
    auto raw = integrate(hermite{2}, term, mem);
    expect_true(std::abs(raw[1]/std::exp(-700.) - 1.) < 1e-12);
    expect_true(std::abs(raw[2]/std::exp(-700.) - 2.) < 1e-12);
    std::vector<double> x(8), mass(4);
    for(size_t column : {0, 1, 2}) {
      save_contributions save(column, x, mass);
      for(bool log : {false, true}) {
        if(log) log_likelihood(hermite{2}, term, mem, 1, save);
        else integrate(hermite{2}, term, mem, save);
        for(size_t k = 0; k < mass.size(); ++k)
          if(x[k] < 0) {
            double const ref = .25*std::exp(-700.)*(1u << column);
            expect_true(std::abs(mass[k]/ref - 1.) < 1e-12);
          }
      }
    }
  }

  test_that("covariance scaling preserves gradient post-processing in a product") {
    // At unit variance the Gaussian score is (x^2 - 1)/2.
    // Accumulate the second moment and finish the score after integration.
    struct moment final : integrand {
      moment() : integrand(gradient) {}
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 2; }
      void eval_log(double const *x, size_t n, double *out, simple_mem_stack<double> &) const override {
        for(size_t i = 0; i < n; ++i) {
          out[i] = 0.;
          out[i+n] = x[i]*x[i];
        }
      }
      void post_process(double *out, simple_mem_stack<double> &) const override {
        out[1] = (out[1] - out[0])/2;
      }
    } model;
    simple_mem_stack<double> mem;
    integrands::likelihood_product product(model);
    auto value = integrate(hermite{3}, product, mem);
    expect_true(std::abs(value[0]-1.) < 1e-14);
    expect_true(std::abs(value[1]) < 1e-14);

    rescale_problem outer(arma::eye<arma::mat>(1,1), product, gradient);
    auto log = log_likelihood(hermite{3}, outer, mem, 2);
    for(double entry : log) expect_true(std::abs(entry) < 1e-14);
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
    double const b = 511.5 * std::log(2.) / 4;
    arma::mat const points = arma::vec{4., 0., -5.};
    for(auto layout : {gradient, full}) {
      exponential a({b}, layout == full), c({-b}, layout == full);
      integrands::likelihood_product product(layout, a, a, c);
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

  test_that("the exact Gaussian shift cancels an overflowing likelihood before scaling") {
    struct tilt final : integrand {
      double a;
      explicit tilt(double a) : integrand(full), a(a) {}
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 3; }
      void eval_log(double const *u, size_t n, double *out,
                    simple_mem_stack<double> &) const override {
        for(size_t i = 0; i < n; ++i) {
          out[i] = a*u[i] - .5*a*a;
          out[i+n] = u[i] - a;
          out[i+2*n] = -1.;
        }
      }
    };
    // Use the exact transform u = a + x independently of mode convergence.
    simple_mem_stack<double> mem;
    for(double a : {0., 40.}) {
      tilt const term(a);
      adaptive_transform const shift(arma::vec{a}, arma::eye<arma::mat>(1,1));
      adaptive_model const shifted(term, shift);
      auto raw = integrate(hermite{3}, shifted, mem);
      expect_true(std::abs(raw[0]-1.) < 1e-12);
      expect_true(std::abs(raw[1]) < 1e-12);
      expect_true(std::abs(raw[2]) < 1e-12);
    }
    // Exercise the fitted transform as well. E[exp(a U)] = exp(a^2/2).
    exponential f({40.});
    adaptive_model adapted(f, mem);
    auto result = log_likelihood(hermite{3}, adapted, mem, 1);
    expect_true(std::abs(result[0]-800.) < 1e-12);
    expect_true(std::abs(result[1]-40.) < 1e-12);
    expect_true(std::abs(result[2]-1.) < 1e-12);

    // The new integrand selects the output layout even when the map is reused.
    exponential score({40.}, false);
    adaptive_model const reused(score, adapted.transform());
    expect_true(reused.log_layout() == gradient);
    auto const first = log_likelihood(hermite{3}, reused, mem, 1);
    expect_true(first.size() == 2);
    expect_true(std::abs(first[0]-800.) < 1e-12);
    expect_true(std::abs(first[1]-40.) < 1e-12);
  }

  test_that("ordinary and log batches agree for a correlated adaptive transform") {
    struct ordinary final : integrand {
      size_t n_vars() const override { return 2; }
      size_t n_out() const override { return 2; }
      void eval(double const *u, size_t n, double *out, simple_mem_stack<double> &) const override {
        for(size_t i = 0; i < n; ++i) {
          double const r = .4*u[i] - .25*u[i+n] - .3;
          out[i] = std::exp(-.5*r*r);
          out[i+n] = r*out[i];
        }
      }
    } raw;
    simple_mem_stack<double> mem;
    normal_kernel term(.3, {.4,-.25}, gradient);
    arma::vec const mu{.25, -.1};
    arma::mat const C{{.7, .2}, {0., 1.3}};
    arma::mat const x{{.2,-1.}, {.5,.3}, {0.,0.}};
    adaptive_transform const map(mu, C.t());
    adaptive_model const ordinary_adapter(raw, map);
    adaptive_model const log_adapter(term, map);
    auto const expected = quadLik::eval(ordinary_adapter, x, mem);
    arma::mat actual(3,2);
    log_adapter.eval_log(x.memptr(), 3, actual.memptr(), mem);
    likelihood_detail::exponentiate(actual.memptr(), 3, 2, gradient);
    expect_true(arma::abs(actual - expected).max() < 1e-14);
    arma::mat u = x*C;
    u.each_row() += mu.t();
    for(size_t i = 0; i < 3; ++i) {
      double const r = arma::dot(u.row(i), term.w) - term.a;
      double const v = arma::det(C)*std::exp(.5*(arma::dot(x.row(i), x.row(i)) -
        arma::dot(u.row(i), u.row(i)) - r*r));
      expect_true(std::abs(actual(i,0)-v) < 1e-14);
      expect_true(std::abs(actual(i,1)-v*r) < 1e-14);
    }
  }

  test_that("the fixed reference ratio cancels before either exponential") {
    simple_mem_stack<double> mem;
    arma::mat const T(1,1,arma::fill::value(.5)), S(1,1,arma::fill::ones);
    double const x = 40.;
    // At u=40 the factor is exp(800) and the ratio is sqrt(2)*exp(-800).
    // For N(0,T), the variance score is (u^2/T^2 - 1/T)/2.
    double const score = 3199., curvature = -12798.;
    for(auto layout : {gradient, full}) {
      exponential term({20.}, layout == full);
      rescale_problem model(T, term, layout, S);
      std::vector<double> result(model.n_out());
      model.eval(&x, 1, result.data(), mem);
      double const expected[]{1., x, score, x*x, x*score, x*score, score*score+curvature};
      for(size_t j = 0; j < result.size(); ++j)
        expect_true(std::abs(result[j]/expected[j] - std::sqrt(2.)) < 1e-12);
    }
  }

  test_that("a value-only log model can supply all covariance derivatives") {
    simple_mem_stack<double> mem;
    arma::vec eta{0.}, weights{1000.};
    arma::mat M(1,1,arma::fill::zeros), S(1,1,arma::fill::ones);
    expected_survival_term<false> survival(eta, weights, M);
    rescale_problem model(S, survival, full);
    auto result = log_likelihood(hermite{3}, model, mem, 1);
    expect_true(std::abs(result[0]+1000.) < 1e-12);
    expect_true(std::abs(result[1]) < 1e-12);
    expect_true(std::abs(result[2]) < 1e-12);
  }

  test_that("the log scale follows every output across batches and signed weights") {
    simple_mem_stack<double> mem;
    // The survival factor is exp(-1000) at every node. The remaining
    // Gaussian moment has log value b'b/2, score b and identity Hessian.
    arma::vec eta{0.}, weights{1000.};
    arma::mat M(1,2,arma::fill::zeros);
    expected_survival_term<false> survival(eta, weights, M);
    exponential term({.4, -.25});
    integrands::likelihood_product product(full, term, survival);
    expect_true(check_adaptive_derivatives(product, {{0.,0.}, {.5,-.4}}, mem).passed());
    arma::vec const expected{-1000. + arma::dot(term.b, term.b)/2, .4, -.25, 1., 0., 0., 1.};
    auto verify = [&](integrand const &problem, auto rule) {
      for(size_t batch : {3, 1024}) {
        auto log = log_likelihood(rule, problem, mem, 2, batch);
        expect_true(arma::abs(arma::vec(log) - expected).max() < 1e-11);
        auto raw = integrate(rule, problem, mem, batch);
        for(double value : raw) expect_true(value == 0.);
      }
    };
    verify(product, hermite{12});
    verify(product, genz_keister_cached{10});
    // A lost log layout would exponentiate the survival term too early.
    adaptive_model copied(product, mem);
    verify(copied, hermite{12});
    adaptive_transform const supplied(term.b, arma::eye<arma::mat>(2,2));
    adaptive_model const exact(product, supplied);
    verify(exact, hermite{3});
    verify(exact, genz_keister_cached{5});
    rescale_problem scaled(arma::eye<arma::mat>(2,2), std::move(product));
    adaptive_model adapted(std::move(scaled), mem);
    verify(adapted, hermite{12});
    verify(adapted, genz_keister_cached{5});
  }

  test_that("extreme logit predictors give finite mode derivatives") {
    arma::mat eta(2,1,arma::fill::value(1000.));
    arma::uvec y{1};
    mixed_mult_logit_term<true> term(eta, y);
    simple_mem_stack<double> mem;
    double const point[]{0., 0.};
    double g[2], h[4];
    expect_true(std::abs(term.log_integrand(point, mem)+std::log(2.)) < 1e-14);
    expect_true(std::abs(term.log_integrand_grad_wrt_point(point, g, mem)+std::log(2.)) < 1e-14);
    term.log_integrand_hess_wrt_point(point, h, mem);
    expect_true((g[0] == .5 && g[1] == -.5));
    expect_true((h[0] == -.25 && h[1] == .25 && h[2] == .25 && h[3] == -.25));
    expect_true(check_adaptive_derivatives(term, {{0.,0.},{.1,-.2}}, mem).passed());
    eta.fill(1e20);
    mixed_mult_logit_term<true> large(eta, y);
    expect_true(check_adaptive_derivatives(large, {{0.,0.},{.1,-.2}}, mem).passed());
  }

  test_that("large offsets and effects preserve small logit differences") {
    arma::mat eta(2, 1);
    eta(0,0) = 1e20;
    eta(1,0) = 1.;
    arma::uvec y{2};
    mixed_mult_logit_term<true> term(eta, y);
    simple_mem_stack<double> mem;
    // The three logits, including the reference, are 0, 0 and 1.
    double const point[]{-1e20, 0.};
    double const p = std::exp(1.) / (2. + std::exp(1.));
    double out[3];
    term.eval(point, 1, out, mem);
    expect_true(std::abs(out[0] - p) < 1e-14);
    expect_true(std::abs(out[1] + p*(1.-p)/2.) < 1e-14);
    expect_true(std::abs(out[2] - p*(1.-p)) < 1e-14);
    expect_true(std::abs(term.log_integrand(point, mem) - std::log(p)) < 1e-14);

    // Both sums round to 1e20, but category 2 has a logit one unit higher.
    double const large[]{0., 1e20};
    term.eval(large, 1, out, mem);
    expect_true(std::abs(out[0] - 1./(1.+std::exp(-1.))) < 1e-14);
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
