#include <RcppArmadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/transform.h>
#include <quadLik/quadrature.h>
#include <quadLik/likelihood.h>
#include <quadLik/quadrature-armadillo.h>
#include <quadLik/gaussian/derivative-check.h>
#include <testthat.h>
#include <quadLik/integrand-mixed-mult-logit-term.h>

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
