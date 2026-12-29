#include <quadLik.h>
#include <testthat.h>

namespace {
using namespace quadLik;
using namespace quadLik::gaussian;
constexpr auto full = likelihood_outputs::value_gradient_hessian;
constexpr auto gradient = likelihood_outputs::value_gradient;

// f(u; b) = exp(b' u). Its marginal log likelihood is b' Sigma b / 2.
struct exponential final : arma_integrand {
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
    integrands::likelihood_product product({&a, &b}, full);
    rescale_problem model(S, product, full);
    adaptive_problem adapted(model, mem);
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
    struct pair_model {
      exponential a, b;
      integrands::likelihood_product product{{&a, &b}, full};
      rescale_problem model;
      pair_model(std::vector<double> const &x, arma::mat const &S):
        a({x[0],x[1]}), b({x[2],x[3]}),
        model(arma::mat{{x[4],x[5]}, {x[5],x[6]}}, product, full, S) {}
      pair_model(pair_model const &) = delete;
      operator integrand const &() const { return model; }
    };
    simple_mem_stack<double> mem;
    arma::mat const S{{.8, .2}, {.2, .5}};
    auto make = [&](std::vector<double> const &x) {
      return pair_model(x, S);
    };
    auto integrate_at = [&](integrand const &problem) {
      adaptive_problem adapted(problem, mem);
      return integrate(hermite{8}, adapted, mem);
    };
    // Keep the reference S fixed. Perturb T11, T21 (= T12) and T22
    // along with both factors' coefficients, before and after integration.
    auto check = [&](arma::mat const &T) {
      std::vector<double> theta{.2, -.3, -.1, .2, T(0,0), T(1,0), T(1,1)};
      std::vector<std::vector<double>> points{{0.,0.}, {.5,-.4}, {.1,.2}, {-.4,.2}};
      expect_true(check_adaptive_derivatives(make(theta), points, mem).passed());
      auto result = check_parameter_derivatives(make, integrate_at, full, theta, points, mem);
      expect_true(result.passed());
    };
    check(S);
    // Exercise the density ratio with different variances and covariance.
    check(arma::mat{{.6, -.1}, {-.1, .9}});
  }

  test_that("one- and two-parameter factors agree across layouts in either order") {
    struct mixed {
      normal_kernel a;
      exponential b;
      integrands::likelihood_product product;
      rescale_problem model;
      mixed(std::vector<double> const &x, bool reverse, likelihood_outputs layout):
        a(x[reverse ? 2 : 0], {.4, -.25}, layout),
        b({x[reverse ? 0 : 1], x[reverse ? 1 : 2]}, layout == full),
        product(reverse ? std::vector<integrand const *>{&b, &a} :
                          std::vector<integrand const *>{&a, &b}, layout),
        model(arma::mat{{x[3],x[4]}, {x[4],x[5]}}, product, layout) {}
      mixed(mixed const &) = delete;
      operator integrand const &() const { return model; }
    };
    simple_mem_stack<double> mem;
    auto integrate_at = [&](integrand const &problem) {
      adaptive_problem adapted(problem, mem);
      return integrate(hermite{8}, adapted, mem);
    };
    for(bool reverse : {false, true}) {
      std::vector<double> theta{.35, -.2, .15, .8, -.1, .6};
      if(reverse) std::rotate(theta.begin(), theta.begin()+1, theta.begin()+3);
      mixed first(theta, reverse, gradient), second(theta, reverse, full);
      // Check the raw factors at several nodes in a single batch.
      arma::mat points{{0.,0.}, {.5,-.4}, {-.3,.2}};
      auto g = quadLik::eval(first.product, points, mem);
      auto h = quadLik::eval(second.product, points, mem);
      expect_true(g.n_cols == 4);
      expect_true(h.n_cols == 13);
      expect_true(std::equal(g.begin(), g.end(), h.begin()));
      auto grad = integrate_at(first), joint = integrate_at(second);
      expect_true(grad.size() == 7);
      expect_true(joint.size() == 43);
      for(size_t j=0; j<grad.size(); ++j)
        expect_true(std::abs(grad[j] - joint[j]) < 1e-12);

      // Rebuild the ordinary covariance transform at each perturbation.
      for(auto layout : {gradient, full}) {
        auto make = [&](std::vector<double> const &x) { return mixed(x, reverse, layout); };
        expect_true(check_adaptive_derivatives(make(theta), {{0.,0.}, {.5,-.4}}, mem).passed());
        expect_true(check_parameter_derivatives(make, integrate_at, layout, theta, {}, mem).passed());
      }
    }
  }

  test_that("one conditional parameter works with one or two random effects") {
    struct single {
      normal_kernel term;
      rescale_problem model;
      single(std::vector<double> const &x, likelihood_outputs layout):
        term(x[0], x.size() == 2 ? arma::vec{.4} : arma::vec{.4, -.25}, layout),
        model(x.size() == 2 ? arma::mat(1,1,arma::fill::value(x[1])) :
              arma::mat{{x[1],x[2]}, {x[2],x[3]}}, term, layout) {}
      single(single const &) = delete;
      operator integrand const &() const { return model; }
    };
    simple_mem_stack<double> mem;
    auto integrate_at = [&](integrand const &p) { return integrate(hermite{16}, p, mem); };
    for(auto layout : {gradient, full}) {
      auto make = [&](std::vector<double> const &x) { return single(x, layout); };
      expect_true(check_parameter_derivatives(make, integrate_at, layout, {.3,.8}, {}, mem).passed());
      expect_true(check_parameter_derivatives(make, integrate_at, layout, {.3,.8,.2,.6}, {}, mem).passed());
    }
  }

  test_that("logit times Weibull supplies the joint gradient including variance") {
    struct joint_model {
      arma::mat eta;
      arma::uvec category{1};
      mixed_mult_logit_term<true> logit;
      mixed_weibull_term<true> weibull;
      integrands::likelihood_product product{{&logit, &weibull}};
      rescale_problem model;
      joint_model(std::vector<double> const &x, arma::mat const &S):
        eta(1, 1, arma::fill::value(x[0])), logit(eta, category),
        weibull(.8, true, x[2], x[1], arma::vec{x[3]}),
        model(arma::mat(1, 1, arma::fill::value(x[4])), product,
              likelihood_outputs::value_gradient, S) {}
      joint_model(joint_model const &) = delete;
      operator integrand const &() const { return model; }
    };
    simple_mem_stack<double> mem;
    constexpr auto layout = likelihood_outputs::value_gradient;
    arma::mat const S(1, 1, arma::fill::value(.4));
    // Logit offset, Weibull offset, shape, loading and shared variance.
    std::vector<double> theta{.3, -.2, 1.2, .25, .4};
    auto make = [&](std::vector<double> const &x) {
      return joint_model(x, S);
    };
    auto integrate_at = [&](integrand const &problem) {
      adaptive_problem adapted(problem, mem);
      return integrate(hermite{24}, adapted, mem);
    };
    std::vector<std::vector<double>> points{{0.}, {-.4}, {.7}};
    expect_true(check_adaptive_derivatives(make(theta), points, mem).passed());
    auto result = check_parameter_derivatives(make, integrate_at, layout, theta, points, mem);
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
      integrands::likelihood_product product({&f,&g,&h}, layout);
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
        integrands::likelihood_product product({&first, &other, &other}, layout);
        std::vector<double> raw(product.n_out());
        double point = 1.;
        product.eval(&point, 1, raw.data(), mem);
        expect_true(std::abs(raw[0] / std::exp(b) - 1.) < 1e-13);
        for(size_t j = 1; j <= 3; ++j)
          expect_true(raw[j] == raw[0]);
      }
    }
  }

  test_that("intermediate products can overflow or underflow before the last factor") {
    // exp(b*u) twice and exp(-b*u) once give exp(b*u). At u = 4,
    // exp(2*b*u) fits in a double but its derivatives overflow.
    // At u = -5 the same partial product underflows.
    simple_mem_stack<double> mem;
    double const b = 511.5 * std::log(2.) / 4.;
    arma::mat const points = arma::vec{4., 0., -5.};
    for(auto layout : {gradient, full}) {
      exponential a({b}, layout == full), c({-b}, layout == full);
      integrands::likelihood_product product({&a, &a, &c}, layout);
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
    CATCH_REQUIRE_THROWS_AS(integrands::likelihood_product({&invalid}, full), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(rescale_problem(S, invalid, full), std::invalid_argument);
    arma::mat bad = S; bad(0,1) = .2;
    CATCH_REQUIRE_THROWS_AS(rescale_problem(bad, term, full), std::invalid_argument);
  }
}
