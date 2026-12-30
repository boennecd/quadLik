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
    arma::vec m{.3, -.1};
    exponential term({.7, -.4});
    rescale_problem scaled(S, term, full);
    adaptive_problem adapted(scaled, mem);
    rescale_shift_problem<> shifted(S, m, term);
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
    check(hermite{7}, shifted);
    check(genz_keister_cached{7}, scaled);
    check(genz_keister{7}, adapted);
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
  }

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
      auto result = check_parameter_derivatives(make, integrate_at, full, theta, mem, points);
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
        expect_true(check_parameter_derivatives(make, integrate_at, layout, theta, mem).passed());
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
      expect_true(check_parameter_derivatives(make, integrate_at, layout, {.3,.8}, mem).passed());
      expect_true(check_parameter_derivatives(make, integrate_at, layout, {.3,.8,.2,.6}, mem).passed());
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
    CATCH_REQUIRE_THROWS_AS(integrands::likelihood_product({&term}), std::invalid_argument);
  }

  test_that("raw derivatives can be representable when the likelihood is not") {
    // A linear likelihood has zero second derivative, even at a point
    // where its value and gradient are both beyond the range of double.
    double linear[]{800., 1., -1.};
    likelihood_detail::exponentiate(linear, 1, 3, full);
    expect_true(linear[2] == 0.);

    struct factor final : integrand {
      double z, score;
      factor(double z, double s, likelihood_outputs layout) : integrand(layout), z(z), score(s) {}
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return log_layout() == full ? 3 : 2; }
      void eval_log(double const *, size_t n, double *out, simple_mem_stack<double> &) const override {
        std::fill_n(out, n, z);
        std::fill_n(out+n, n, score);
        if(n_out() == 3) std::fill_n(out+2*n, n, 0.);
      }
    };
    simple_mem_stack<double> mem;
    for(auto layout : {gradient, full}) {
      // At parameter zero, f(t) = a * exp(t/a) gives f(0) = a and f'(0) = 1.
      for(double a : {1e-200, 1e200}) {
        factor f(std::log(a), 1/a, layout), g(std::log(3.), 0., layout);
        auto single = integrate(hermite{1}, f, mem);
        expect_true(std::abs(single[1] - 1.) < 1e-12);
        if(layout == full)
          expect_true(std::abs(single[2]*a - 1.) < 1e-12);
        integrands::likelihood_product product({&f, &f, &g}, layout);
        auto raw = quadLik::eval(product, arma::mat(1,1,arma::fill::zeros), mem);
        expect_true((a < 1 ? raw[0] == 0 : std::isinf(raw[0])));
        for(size_t j : {1,2}) expect_true(std::abs(raw[j]/a - 3.) < 1e-12);
        expect_true(raw[3] == 0.);
        if(layout == full)
          for(size_t j : {4,5,7,8}) expect_true(std::abs(raw[j]-3.) < 1e-12);
      }
    }
  }

  test_that("a small likelihood offsets a large score product across batches") {
    struct tail final : integrand {
      double z, score, other;
      tail(double z, double score, double other = 0.)
        : integrand(full), z(z), score(score), other(other) {}
      size_t n_vars() const override { return 2; }
      size_t n_out() const override { return 3; }
      void eval_log(double const *x, size_t n, double *out, simple_mem_stack<double> &) const override {
        for(size_t k = 0; k < n; ++k) {
          out[k] = x[k] < 0 ? z : other;
          out[k+n] = x[k] < 0 ? score : 0.;
          out[k+2*n] = 0.;
        }
      }
    };
    simple_mem_stack<double> mem;
    // The small term is negligible in the value. It supplies all derivatives.
    // In separate batches s^2 can overflow or the scale change can underflow.
    for(size_t batch : {2, 128})
      for(auto const &term : {tail(-600., std::exp(400.)), tail(-800., std::exp(340.))}) {
        auto log = log_likelihood(hermite{2}, term, mem, 1, batch);
        expect_true(std::abs(log[1]/std::exp(term.z + std::log(term.score)) - 1.) < 1e-12);
        expect_true(std::abs(log[2]/std::exp(term.z + 2*std::log(term.score)) - 1.) < 1e-12);
      }

    // Keep the small raw derivatives even though exp(-700 - 700) is zero.
    tail const term(-700., 2., 700.);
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

  test_that("a product preserves the Gaussian mean and covariance scores") {
    simple_mem_stack<double> mem;
    arma::vec eta{0.}, weights{0.}, m{.1};
    arma::mat M(1,1,arma::fill::zeros), S(1,1,arma::fill::value(.5));
    expected_survival_term<false> constant(eta, weights, M);
    rescale_shift_problem<true> model(S, m, constant);
    auto value = integrate(hermite{3}, integrands::likelihood_product({&model}), mem);
    expect_true(std::abs(value[0]-1.) < 1e-14);
    expect_true(std::abs(value[1]) < 1e-14);
    expect_true(std::abs(value[2]) < 1e-14);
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

  test_that("three exponential factors give every gradient and Hessian entry") {
    // exp(b*u) twice and exp(-b*u) once give exp(b*u).
    simple_mem_stack<double> mem;
    double const b = 511.5 * std::log(2.) / 4;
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
    struct shifted final : integrand {
      tilt term;
      explicit shifted(double a) : integrand(full), term(a) {}
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 3; }
      void eval_log(double const *x, size_t n, double *out,
                    simple_mem_stack<double> &mem) const override {
        gaussian::detail::adaptive_batch(term, arma::vec{term.a}, arma::eye<arma::mat>(1,1),
                                         0., x, n, out, mem);
      }
    };
    simple_mem_stack<double> mem;
    for(double a : {0., 40.}) {
      auto raw = integrate(hermite{3}, shifted(a), mem);
      expect_true(std::abs(raw[0]-1.) < 1e-12);
      expect_true(std::abs(raw[1]) < 1e-12);
      expect_true(std::abs(raw[2]) < 1e-12);
    }
    // Exercise the fitted transform as well. E[exp(a U)] = exp(a^2/2).
    exponential f({40.});
    adaptive_problem adapted(f, mem);
    auto result = log_likelihood(hermite{3}, adapted, mem, 1);
    expect_true(std::abs(result[0]-800.) < 1e-12);
    expect_true(std::abs(result[1]-40.) < 1e-12);
    expect_true(std::abs(result[2]-1.) < 1e-12);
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
    double const jacobian = std::log(.7*1.3);
    arma::mat expected(3,2), actual(3,2);
    gaussian::detail::adaptive_batch(raw, mu, C, jacobian, x.memptr(), 3, expected.memptr(), mem);
    gaussian::detail::adaptive_batch(term, mu, C, jacobian, x.memptr(), 3, actual.memptr(), mem);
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
    integrands::likelihood_product product({&term, &survival}, full);
    expect_true(check_adaptive_derivatives(product, {{0.,0.}, {.5,-.4}}, mem).passed());
    adaptive_problem adapted(product, mem);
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
    verify(adapted, hermite{12});
    verify(product, genz_keister_cached{10});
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
    expect_true(std::abs(term.log_integrand_grad(point, g, mem)+std::log(2.)) < 1e-14);
    term.log_integrand_hess(point, h, mem);
    expect_true((g[0] == .5 && g[1] == -.5));
    expect_true((h[0] == -.25 && h[1] == .25 && h[2] == .25 && h[3] == -.25));
    expect_true(check_adaptive_derivatives(term, {{0.,0.},{.1,-.2}}, mem).passed());
    eta.fill(1e20);
    expect_true(check_adaptive_derivatives(term, {{0.,0.},{.1,-.2}}, mem).passed());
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
