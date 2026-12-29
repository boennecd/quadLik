# quadLik 0.1.0

This is the first release of quadLik.

* C++ likelihood products and Gaussian wrappers own their models by default.
  You can return a model from a factory and integrate it later.
  Pass factors directly to `likelihood_product(layout, first, second)`.
  Use `std::cref` to borrow a live model explicitly.
