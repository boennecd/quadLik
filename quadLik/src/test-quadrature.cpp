#include <RcppArmadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/genz-keister.h>
#include <quadLik/gaussian/transform.h>
#include <quadLik/quadrature.h>
#include <quadLik/likelihood.h>
#include <quadLik/quadrature-armadillo.h>
#include <quadLik/gaussian/derivative-check.h>
#include <testthat.h>
#include <quadLik/integrand-mixed-mult-logit-term.h>
#include <thread>
#include <utility>

using namespace quadLik;

namespace {
constexpr size_t n_vars{3};
// Add the random intercept means to the predictors once per outcome.
arma::vec const mu{-0.408, -0.863, -0.36};
arma::mat const eta1
{
  ([]{
    arma::mat out{-0.231792563572526, 0.539682839997113, -0.00460151582956314, 0.435237016528845, 0.983812189660966, -0.239929641131312};
    out.reshape(n_vars, 2);
    out.each_col() += mu;
    return out;
  })()
};
arma::mat const eta2
{
  ([]{
    arma::mat out{0.554890442639589, 0.869410462211818, -0.575714957434684, 0.303347532171756, -0.748889808077365, -0.465558662544936};
    out.reshape(n_vars, 2);
    out.each_col() += mu;
    return out;
  })()
};
arma::mat const Sigma
{
  ([]{
    arma::mat out{1.07173376588632, 0.760530258851724, -0.920427236518008, 0.760530258851724, 3.4214999078618, -1.56325086522103, -0.920427236518008, -1.56325086522103, 2.44510218991128};
    out.reshape(n_vars, n_vars);
    return out;
  })()
};
arma::uvec const which_cat1{0, 1},
                 which_cat2{2, 3};

} // namespace

/*
 eta <- matrix(c(-0.231792563572526, 0.539682839997113, -0.00460151582956314, 0.435237016528845, 0.983812189660966, -0.239929641131312, 0.554890442639589, 0.869410462211818, -0.575714957434684, 0.303347532171756, -0.748889808077365, -0.465558662544936), 3)
 Sigma <- matrix(c(1.07173376588632, 0.760530258851724, -0.920427236518008, 0.760530258851724, 3.4214999078618, -1.56325086522103, -0.920427236518008, -1.56325086522103, 2.44510218991128), 3)
 which_cat <- 1:4
 m <- c(-0.408, -0.863, -0.36)
 n <- NCOL(Sigma)
 */

context("Likelihood products and Gaussian transformations") {
  test_that("mixed logit with offsets passes the adaptive GHQ derivative check") {
    simple_mem_stack<double> mem;
    mixed_mult_logit_term<false> logit1(eta1, which_cat1),
                                 logit2(eta2, which_cat2);
    integrands::likelihood_product combined(logit1, logit2);
    gaussian::rescale_problem problem(Sigma, std::move(combined));

    std::vector<double> const point{0.185962568968534, 0.452962242998183, -0.259155992884189};
    // Independent R reference for the shifted log likelihood.
    expect_true(std::abs(problem.log_integrand(point.data(), mem) - (-6.05734159519078)) < 1e-8);
    auto const result = gaussian::check_adaptive_derivatives(
      problem, {point, {0., 0., 0.}, {.2, .4, -.3}, {-.5, .2, .6}}, mem, 0, {}, 1e-9, 1e-8);
    expect_true(result.passed());
  }

  test_that("predictor offsets recover the mean gradient in mixed logit") {
    /*
     brute_ests <- apply(mvtnorm::rmvnorm(1e5, mean = m, sigma = Sigma), 1L, \(u){
     exp_lp <- exp(eta + u)
     denom <- 1 + colSums(exp_lp)
     num <- mapply(
     \(i, j) if(i == 1L) 1 else exp_lp[i - 1L, j], i = which_cat,
     j = 1:NCOL(eta))
     prod(num / denom)
     })
     dput(3 * sd(brute_ests) / sqrt(length(brute_ests)))
     dput(mean(brute_ests))


     fn <- \(x){
     e <- x[seq_along(eta)] |> matrix(nrow = NROW(eta))
     x <- x[-seq_along(eta)]
     m <- x[seq_along(m)]

     S <- matrix(0, NROW(Sigma), NROW(Sigma))
     S[lower.tri(S, TRUE)] <- tail(x, -length(m))
     S[upper.tri(S)] <- t(S)[upper.tri(S)]

     quadLik::mixed_mult_logit_term(
     eta = e + m, Sigma = S, which_category = which_cat - 1L,
     order = 15L)
     }
     num_grad <- numDeriv::grad(fn, c(eta, m, Sigma[lower.tri(Sigma, TRUE)]),
     method.args = list(r = 6, eps = 1e-1))

     num_grad |> dput()
     */
    constexpr double true_fn{0.00144470445976081},
                      eps_fn{1.29621913929005e-05},
                   true_gr[]{-0.000235551071111068, -0.00036810547574373, -0.000423603741075054, 0.00108780516207751, -0.000445235900277989, -0.000296595402502146, -0.000419721393689893, 0.00102122464060735, -0.000233658457445976, -0.000459892629013978, -0.000139955045955368, 0.00110639788457643, -2.73599354622007e-05, 6.79282196413751e-05, 0.000152540244932557, -0.000274558297997265, 0.000161896831165138, 1.473873586903026e-05, -0.00014932776147236, -3.20654784711128e-05, -0.000145233384204499};

    simple_mem_stack<double> mem;
    auto const dat = gaussian::hermite_rule(15);

    {
      mixed_mult_logit_term<false> logit_term1(eta1, which_cat1),
                                   logit_term2(eta2, which_cat2);

      integrands::likelihood_product prob_comb(logit_term1, logit_term2);
      gaussian::rescale_problem prob(Sigma, std::move(prob_comb));
      gaussian::adaptive_model prob_adap(std::move(prob), mem);

      auto res = integrate(dat, prob_adap, mem);
      expect_true(res.size() == 1);
      expect_true(std::abs(res[0] - true_fn) < eps_fn);
    }

    mixed_mult_logit_term<true> logit_term1(eta1, which_cat1),
                                logit_term2(eta2, which_cat2);

    integrands::likelihood_product prob_comb(logit_term1, logit_term2);
    gaussian::rescale_problem prob(Sigma, std::move(prob_comb), likelihood_outputs::value_gradient);
    gaussian::adaptive_model prob_adap(std::move(prob), mem);

    auto res = integrate(dat, prob_adap, mem);

    size_t const n_grad = std::distance(std::begin(true_gr), std::end(true_gr));
    size_t const n_eta = eta1.n_elem + eta2.n_elem;
    CATCH_REQUIRE(res.size() == 1 + n_grad - n_vars);
    expect_true(std::abs(res[0] - true_fn) < eps_fn);
    for(size_t i = 0; i < n_eta; ++i)
      expect_true(std::abs(res[1+i] - true_gr[i]) < 1e-4 * std::abs(true_gr[i]));

    // Each mean contributes to the same category in all four outcomes.
    arma::mat const d_eta(res.data() + 1, n_vars, n_eta / n_vars);
    arma::vec const d_mu = arma::sum(d_eta, 1);
    for(size_t j = 0; j < n_vars; ++j) {
      double const ref = true_gr[n_eta+j];
      expect_true(std::abs(d_mu[j] - ref) < 1e-3 * std::abs(ref));
    }
    for(size_t i = n_eta + n_vars; i < n_grad; ++i)
      expect_true(std::abs(res[1+i-n_vars] - true_gr[i]) < 1e-3 * std::abs(true_gr[i]));
  }

}

namespace downstream {
struct point_rule { double point; };

template<class T>
inline void integrate_rule(T *out, point_rule rule, quadLik::integrand const &f,
                           quadLik::simple_mem_stack<double> &mem) {
  f.eval(&rule.point, 1, out, mem);
  f.post_process(out, mem);
}

// Simpson's rule on [0,1] demonstrates the optional interface for custom rules.
struct simpson {};
inline size_t rule_point_count(simpson, size_t) { return 3; }
inline void integrate_rule(double *out, simpson, quadLik::integrand const &f,
                           quadLik::simple_mem_stack<double> &mem,
                           quadLik::contribution_writer &writer) {
  if(f.n_vars() != 1 || f.n_out() != 1)
    throw std::invalid_argument("Expected a scalar function of one variable");
  double const x[]{0., .5, 1.}, w[]{1./6, 4./6, 1./6};
  quadLik::simple_mem_stack<double>::scope scratch(mem);
  double *values = mem.get(3 * f.n_out());
  {
    quadLik::simple_mem_stack<double>::scope callback(mem);
    writer.eval(x, 3, values, mem, w);
  }
  *out = std::inner_product(values, values + 3, w, 0.);
  f.post_process(out, mem);
}
}

context("Downstream integration rules") {
  test_that("a custom rule saves raw contributions before post-processing") {
    struct square final : quadLik::integrand {
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 1; }
      void eval(double const *x, size_t n, double *out,
                quadLik::simple_mem_stack<double> &) const override {
        for(size_t i = 0; i < n; ++i) out[i] = x[i]*x[i];
      }
      void post_process(double *out, quadLik::simple_mem_stack<double> &) const override {
        *out += 1.;
      }
    } f;
    downstream::simpson rule;
    auto n = quadLik::n_points(rule, f.n_vars());
    std::vector<double> x(n), mass(n);
    quadLik::simple_mem_stack<double> mem;
    auto const result = quadLik::integrate(rule, f, mem, quadLik::save_contributions(0, x, mass));
    expect_true(x == std::vector<double>({0., .5, 1.}));
    expect_true(mass == std::vector<double>({0., 1./6, 1./6}));
    expect_true(std::abs(result[0] - 4./3) < 1e-14);
    auto const saved = quadLik::integrate_with_contributions(rule, f, mem);
    expect_true(arma::approx_equal(saved.points, arma::vec(x), "absdiff", 0.));
    expect_true(arma::approx_equal(saved.mass, arma::vec(mass), "absdiff", 0.));
    expect_true(saved.sums[0] == result[0]);
    std::fill(mass.begin(), mass.end(), 0.);
    auto log_value = quadLik::log_likelihood(rule, f, mem, 1, quadLik::save_contributions(0, x, mass));
    expect_true(std::abs(log_value[0] - std::log(result[0])) < 1e-14);
    expect_true(mass == std::vector<double>({0., 1./6, 1./6}));
  }

  test_that("dispatch finds the rule and protects the caller's workspace") {
    struct identity final : quadLik::integrand {
      size_t n_vars() const override { return 1; }
      size_t n_out() const override { return 1; }
      void eval(double const *x, size_t, double *out,
                quadLik::simple_mem_stack<double> &mem) const override {
        mem.reset_to_mark();
        *mem.get(1) = -1.;
        *out = *x;
      }
    } f;
    quadLik::simple_mem_stack<double> mem;
    double *sentinel = mem.get(1);
    *sentinel = 7.;
    auto const result = quadLik::integrate(downstream::point_rule{3.}, f, mem);
    expect_true(result[0] == 3.);
    auto const log = quadLik::log_likelihood(downstream::point_rule{3.}, f, mem, 1);
    expect_true(log[0] == std::log(3.));
    expect_true(*sentinel == 7.);
  }
}

namespace {
// log g(u) = -(a - sum(u))^2 / 2. The posterior precision is I + 11'.
struct gaussian_kernel final : integrand {
  size_t d;
  double a;
  bool score;
  mutable size_t gradient_calls = 0;
  gaussian_kernel(size_t d, double a, bool score): d(d), a(a), score(score) {}
  size_t n_vars() const override { return d; }
  size_t n_out() const override { return score ? 2 : 1; }
  void eval(double const *x, size_t n, double *out, simple_mem_stack<double> &mem) const override {
    // A legacy callback may rewind its workspace before asking for scratch.
    mem.reset_to_mark();
    simple_mem_stack<double>::scope scratch(mem);
    auto r = mem.get(n);
    for(size_t i = 0; i < n; ++i) {
      r[i] = -a;
      for(size_t j = 0; j < d; ++j) r[i] += x[i+j*n];
      out[i] = std::exp(-.5*r[i]*r[i]);
      if(score) out[i+n] = r[i]*out[i];
    }
  }
  double log_integrand(double const *x, simple_mem_stack<double> &) const override {
    double const r = std::accumulate(x, x+d, -a);
    return -.5*r*r;
  }
  double log_integrand_grad_wrt_point(double const *x, double *g, simple_mem_stack<double> &mem) const override {
    ++gradient_calls;
    std::fill_n(g, d, -std::accumulate(x, x+d, -a));
    return log_integrand(x, mem);
  }
  void log_integrand_hess_wrt_point(double const *, double *H, simple_mem_stack<double> &) const override {
    std::fill_n(H, d*d, -1.);
  }
};
}

context("Reusable Gaussian transforms") {
  using namespace quadLik::gaussian;

  test_that("the supplied lower factor maps columns and owns its inputs") {
    arma::vec center{1., -2.};
    arma::mat L{{2., 0.}, {.5, 3.}};
    adaptive_transform const map(center, L);
    center.zeros();
    L.eye();
    expect_true(map.n_vars() == 2);
    expect_true(map.status() == adaptation_status::success);
    expect_true(std::abs(map.log_det() - std::log(6.)) < 1e-14);

    double const x[]{1., -2., 0., 3., 1., -1.};
    double u[6], correction[3];
    map.apply(x, 3, u, correction);
    for(size_t i = 0; i < 3; ++i) {
      double const a = 1 + 2*x[i], b = -2 + .5*x[i] + 3*x[i+3];
      expect_true(u[i] == a);
      expect_true(u[i+3] == b);
      double const log_ratio = std::log(6.) + .5*(x[i]*x[i] + x[i+3]*x[i+3] - a*a - b*b);
      expect_true(std::abs(correction[i] - log_ratio) < 1e-14);
    }
  }

  test_that("an empty transform cannot process a batch after a move") {
    constexpr size_t d = 17;
    adaptive_transform source(arma::zeros<arma::vec>(d), arma::eye<arma::mat>(d,d));
    adaptive_transform target(std::move(source));
    double x[d]{}, u[d], correction;
    target.apply(x, 1, u, &correction);
    expect_true(target.n_vars() == d);
    expect_true(correction == 0.);
    // A move may leave the original storage intact on some Armadillo versions.
    if(!source.n_vars())
      CATCH_REQUIRE_THROWS_AS(source.apply(x, 1, u, &correction), std::invalid_argument);
  }

  test_that("the log determinant stays finite when the determinant underflows") {
    arma::vec const center{0., 0.};
    arma::mat const L{{1e-200, 0.}, {0., 1e-200}};
    adaptive_transform const map(center, L);
    double u[2], correction;
    map.apply(center.memptr(), 1, u, &correction);
    expect_true(std::abs(correction - 2*std::log(1e-200)) < 1e-12);
  }

  test_that("invalid supplied transforms fail before quadrature") {
    double const nan = std::numeric_limits<double>::quiet_NaN();
    arma::vec const center{0., 0.};
    arma::mat const eye = arma::eye<arma::mat>(2,2);
    auto invalid = [](arma::vec const &m, arma::mat const &L) {
      CATCH_REQUIRE_THROWS_AS(adaptive_transform(m, L), std::invalid_argument);
    };
    invalid(arma::vec(), arma::mat());
    invalid(center, arma::mat(1,2));
    invalid(center, arma::mat(2,1));
    invalid({nan, 0.}, eye);
    invalid(center, {{1., 0.}, {nan, 1.}});
    invalid(center, {{1., .01}, {0., 1.}});
    invalid(center, {{0., 0.}, {0., 1.}});
    invalid(center, {{1., 0.}, {0., -1.}});
    gaussian_kernel f(1, 0., false);
    adaptive_transform const map(center, eye);
    CATCH_REQUIRE_THROWS_AS(adaptive_model(f, map), std::invalid_argument);
    simple_mem_stack<double> mem;
    gaussian_kernel empty(0, 0., false);
    CATCH_REQUIRE_THROWS_AS(adaptive_transform(empty, mem), std::invalid_argument);
  }

  test_that("identity can mean success or either fallback") {
    struct constant final : integrand {
      arma::mat curvature = arma::zeros<arma::mat>(1, 1);
      size_t n_vars() const override { return curvature.n_rows; }
      size_t n_out() const override { return 1; }
      void eval(double const *, size_t n, double *out, simple_mem_stack<double> &) const override {
        std::fill_n(out, n, 1.);
      }
      double log_integrand(double const *, simple_mem_stack<double> &) const override { return 0.; }
      double log_integrand_grad_wrt_point(double const *, double *g, simple_mem_stack<double> &) const override {
        std::fill_n(g, n_vars(), 0.);
        return 0.;
      }
      void log_integrand_hess_wrt_point(double const *, double *H, simple_mem_stack<double> &) const override {
        std::copy(curvature.begin(), curvature.end(), H);
      }
    } f;
    simple_mem_stack<double> mem;
    auto check = [&](auto const &problem, adaptation_status expected) {
      auto const &map = problem.transform();
      expect_true(map.status() == expected);
      expect_true(map.mode().is_zero());
      expect_true(arma::approx_equal(map.lower_factor(), arma::eye(f.n_vars(), f.n_vars()),
                                     "absdiff", 0.));
      expect_true(map.log_det() == 0.);
      expect_true(std::abs(integrate(hermite{5}, problem, mem)[0] - 1.) < 1e-14);
    };
    check(adaptive_model(f, mem), adaptation_status::success);
    adaptive_options limited;
    limited.max_it = 0;
    check(adaptive_model(f, mem, limited), adaptation_status::optimizer_failure);
    expect_true(adaptive_transform(f, mem, limited).status() == adaptation_status::optimizer_failure);
    double const inf = std::numeric_limits<double>::infinity();
    for(double h : {1., 2., inf, -inf, std::numeric_limits<double>::quiet_NaN()}) {
      f.curvature[0] = h;
      check(adaptive_model(f, mem), adaptation_status::invalid_curvature);
    }

    // At a stationary point, vary only the Hessian returned by the callback.
    // The prior adds one to the negative log curvature.
    f.curvature[0] = -3.;
    adaptive_transform const scalar(f, mem);
    expect_true(scalar.status() == adaptation_status::success);
    expect_true(scalar.lower_factor()[0] == .5);
    expect_true(std::abs(scalar.log_det() - std::log(.5)) < 1e-15);

    // Precision [5,b; b,1] exercises both the direct and LAPACK paths.
    for(double b : {1., 2.}) {
      f.curvature = {{-4., -b}, {-b, 0.}};
      adaptive_transform const map(f, mem);
      double const x = 1. / std::sqrt(5. - b*b);
      arma::mat const expected{{x, 0.}, {-b*x, 1.}};
      expect_true(map.status() == adaptation_status::success);
      expect_true(arma::approx_equal(map.lower_factor(), expected, "absdiff", 1e-14));
      expect_true(std::abs(map.log_det() - std::log(x)) < 1e-14);
    }

    f.curvature = {{-1., 1.}, {1., -1.}};
    for(double delta : {0., 1e-13}) {
      f.curvature(0,1) = 1. + delta;
      expect_true(adaptive_transform(f, mem).status() == adaptation_status::success);
    }
    f.curvature(0,1) = 1.01;
    check(adaptive_model(f, mem), adaptation_status::invalid_curvature);
    f.curvature(0,1) = inf;
    check(adaptive_model(f, mem), adaptation_status::invalid_curvature);
    f.curvature = {{0., 2.}, {2., 0.}};
    check(adaptive_model(f, mem), adaptation_status::invalid_curvature);
  }

  test_that("one fit serves both rules, different output counts and independent workers") {
    simple_mem_stack<double> mem;
    for(size_t d : {1, 2}) {
      double const a = 1.5;
      gaussian_kernel value(d, a, false), score(d, a, true);
      adaptive_transform const fitted(value, mem);
      size_t const calls = value.gradient_calls;
      expect_true(calls > 0);
      expect_true(fitted.status() == adaptation_status::success);
      arma::mat const covariance = fitted.lower_factor()*fitted.lower_factor().t();
      for(size_t i = 0; i < d; ++i) {
        expect_true(std::abs(fitted.mode()[i] - a/(1+d)) < 1e-10);
        for(size_t j = 0; j < d; ++j)
          expect_true(std::abs(covariance(i,j) - ((i == j) - 1./(1+d))) < 1e-14);
      }

      adaptive_transform const restored(fitted.mode(), fitted.lower_factor());
      adaptive_model const one(std::cref(value), fitted);
      adaptive_model const both(std::cref(score), restored);
      auto const gh = hermite_rule(5);
      auto const gk = make_genz_keister_grid(d, 5, 2);
      double const expected = std::exp(-.5*a*a/(1+d))/std::sqrt(1+d);
      double other[2], result[2];
      std::thread worker([&] {
        simple_mem_stack<double> local;
        integrate(other, gk, both, local);
      });
      integrate(result, gh, both, mem, 5);
      worker.join();
      auto const saved = integrate_with_contributions(gh, both, mem, 1, 5);
      expect_true(std::abs(arma::accu(saved.mass) - result[1]) < 1e-13);
      for(size_t i = 0; i < d; ++i)
        expect_true(std::abs(arma::mean(saved.points.col(i)) - fitted.mode()[i]) < 1e-13);
      for(auto out : {other, result}) {
        expect_true(std::abs(out[0] - expected) < 1e-13);
        expect_true(std::abs(out[1] + expected*a/(1+d)) < 1e-13);
      }
      expect_true(std::abs(integrate(gh, one, mem)[0] - expected) < 1e-13);
      expect_true(value.gradient_calls == calls);
      expect_true(score.gradient_calls == 0);
    }
  }

  test_that("log corrections keep the physical nodes fixed for a density-score Hessian") {
    // At s = 1, g(b) = exp(-1000 - (b-1)^2/2), b = s*u, gives a
    // N(1/2, 1/2) posterior. GH3 integrates its first four moments exactly.
    auto const rule = hermite_rule(3);
    simple_mem_stack<double> mem;
    auto score = [&](double log_sd) {
      double const s = std::exp(log_sd);
      arma::mat L(1,1);
      L[0] = std::sqrt(.5)/s;
      adaptive_transform const map(arma::vec{.5/s}, L);
      simple_mem_stack<double>::scope scratch(mem);
      auto u = mem.get(rule.n_nodes*map.n_vars());
      auto log_value = mem.get(rule.n_nodes);
      map.apply(rule.nodes, rule.n_nodes, u, log_value);
      for(size_t i = 0; i < rule.n_nodes; ++i) {
        double const b = s*u[i], r = b - 1.;
        expect_true(std::abs(b - (.5 + std::sqrt(.5)*rule.nodes[i])) < 1e-14);
        log_value[i] += -1000 - .5*r*r;
      }
      double const peak = *std::max_element(log_value, log_value+rule.n_nodes);
      double mass = 0., derivative = 0.;
      for(size_t i = 0; i < rule.n_nodes; ++i) {
        double const w = rule.weights[i]*std::exp(log_value[i] - peak);
        mass += w;
        derivative += w*(u[i]*u[i] - 1.);
      }
      return derivative/mass;
    };
    // For t = log(s), the score is E[u^2 - 1] and its derivative is
    // Var(u^2) - 2 E[u^2] = -1/2 at t = 0.
    expect_true(std::abs(score(0.) + .25) < 1e-12);
    double const h = 1e-5, hessian = (score(h) - score(-h))/(2*h);
    expect_true(std::abs(hessian + .5) < 1e-8);
  }
}
