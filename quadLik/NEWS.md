# quadLik 0.1.0

This is the first release of quadLik.

* In C++, use `quadLik::n_points()` to size your buffers. Pass
  `quadLik::save_contributions()` to `quadLik::integrate()` to save the
  transformed points and their weighted contributions to one output.
  Use `quadLik::integrate_with_contributions()` to allocate and return
  the sums, points and masses as Armadillo objects.

* Use `quadLik::gaussian::adaptive_transform` to fit a Gaussian transform
  once or supply a mode and lower triangular factor. Reuse it across
  integrands, check for fallback to fixed nodes and get the log correction
  for each node.
