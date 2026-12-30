# quadLik 0.1.0

This is the first release of quadLik.

* C++ likelihood products and Gaussian wrappers own their models by default.
  You can return a model from a factory and integrate it later.
  Pass factors directly to `likelihood_product(layout, first, second)`.
  Use `std::cref` to borrow a live model explicitly.
* You can also use `std::cref` to borrow individual Armadillo inputs
  in the survival, mixed logit and Weibull terms. Moving a term into
  a Gaussian wrapper preserves these references.

* In C++, use `quadLik::n_points()` to size your buffers. Pass
  `quadLik::save_contributions()` to `quadLik::integrate()` to save the
  transformed points and their weighted contributions to one output.
  Use `quadLik::integrate_with_contributions()` to allocate and return
  the sums, points and masses as Armadillo objects.
