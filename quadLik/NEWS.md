# quadLik 0.1.0

This is the first release of quadLik.

* C++ likelihood products and Gaussian wrappers own their models by default.
  You can return a model from a factory and integrate it later.
  Pass factors directly to `likelihood_product(layout, first, second)`.
  Use `std::cref` to borrow a live model explicitly.
* To customize the mode search, set the fields you need in
  `quadLik::gaussian::adaptive_options` and pass the object as the third
  argument to `adaptive_model` or `adaptive_transform`. Omit it to use the defaults.
* You can also use `std::cref` to borrow individual Armadillo inputs
  in the survival, mixed logit and Weibull terms. Moving a term into
  a Gaussian wrapper preserves these references.
* For a Gaussian mean `m`, use `rescale_problem` and evaluate your model
  at `m + v` for each centered random effect vector `v`.
* For positive likelihoods, return the log likelihood in `eval_log()`.
  Add the score and then the full log Hessian only as needed.
  Use the same callback for each factor in
  `likelihood_product`. The Gaussian rules combine the log contributions
  before exponentiation. Call `log_likelihood()` with the rule to keep
  the result on the log scale when the raw likelihood is too small.
* For adaptive quadrature, use `log_integrand_grad_wrt_point()` and
  `log_integrand_hess_wrt_point()` for derivatives with respect to the
  integration variables.
* `check_parameter_derivatives()` checks `eval_log()` directly at the
  supplied points for a log layout. Return `log_likelihood()` from
  `integrate_at` to check the marginal log likelihood and its derivatives.
* Mixed multinomial logit terms support large finite predictors.
* In C++, use `quadLik::n_points()` to size your buffers. Pass
  `quadLik::save_contributions()` to `quadLik::integrate()` to save the
  transformed points and their weighted contributions to one output.
  Use `quadLik::integrate_with_contributions()` to allocate and return
  the sums, points and masses as Armadillo objects.
* Use `quadLik::gaussian::adaptive_transform` to fit a Gaussian transform
  once or supply a mode and lower triangular factor. Reuse it across
  integrands. Pass `std::cref(transform)` to borrow it instead of copying it.
  If adaptation fails, quadrature falls back to fixed nodes as before.
  The new `status()` member reports whether adaptation succeeded and,
  if it failed, why.
* Pass an output buffer as the first argument of `log_likelihood()` to
  reuse storage across clusters. Supply space for `model.n_out()` doubles.
