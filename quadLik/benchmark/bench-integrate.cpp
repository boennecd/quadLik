#include <RcppArmadillo.h>
#include <quadLik/core.h>
#include <chrono>

// [[Rcpp::depends(psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

// Time ordinary integrate() calls. Prepare the rule once and include the
// mode search in each adaptive call. Return the value and gradient as well.
// [[Rcpp::export(rng = false)]]
Rcpp::List time_integrate(int d, bool sparse, bool adapt) {
  using namespace quadLik;
  simple_mem_stack<double> mem;
  arma::mat S(d, d, arma::fill::eye);
  S *= .5;
  S += .1;
  arma::mat design(2, d);
  for(int i = 0; i < d; ++i) {
    design(0,i) = .2 * (i+1);
    design(1,i) = -.3 / (i+1);
  }
  arma::vec const eta{-.5, .2}, weights{.4, .7};
  expected_survival_term<true> const conditional(
    std::cref(eta), std::cref(weights), std::cref(design));
  gaussian::rescale_problem const model(S, std::cref(conditional));
  auto time_rule = [&](auto const &rule) {
    std::vector<double> out(model.n_out());
    auto run = [&] {
      if(adapt) {
        gaussian::adaptive_problem adapted(std::cref(model), mem);
        integrate(out.data(), rule, adapted, mem);
      } else
        integrate(out.data(), rule, model, mem);
    };
    for(int i = 0; i < 5; ++i) run();
    int const reps = d == 1 ? (adapt ? 250 : 1500) : 40;
    auto const start = std::chrono::steady_clock::now();
    for(int i = 0; i < reps; ++i) run();
    std::chrono::duration<double, std::micro> us = std::chrono::steady_clock::now() - start;
    return Rcpp::List::create(Rcpp::Named("us") = us.count() / reps,
                              Rcpp::Named("result") = out);
  };
  if(sparse) return time_rule(gaussian::make_genz_keister_grid(d, 7));
  return time_rule(gaussian::hermite_rule(8));
}
