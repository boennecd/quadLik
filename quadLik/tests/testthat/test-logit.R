test_that(desc = "equal extreme predictors split the nonreference mass", code = {
  eta <- matrix(data = 1000, nrow = 2L, ncol = 1L)
  S <- diag(x = 2L)
  value <- mixed_mult_logit_term(
    eta = eta, Sigma = S, which_category = 1L, order = 15L, use_adaptive = FALSE)
  score <- mixed_mult_logit_term_grad(
    eta = eta, Sigma = S, which_category = 1L, order = 15L, use_adaptive = FALSE)

  # The reference probability is negligible. Integrate p(1-p) on the same grid.
  rule <- hermite_rule(order = 15L)
  p <- plogis(q = outer(X = rule$x, Y = rule$x, FUN = "-"))
  slope <- sum(outer(X = rule$w, Y = rule$w) * p * (1 - p))
  expect_equal(object = value, expected = .5, tolerance = 1e-14)
  expect_equal(object = attr(x = score, which = "Value"), expected = .5, tolerance = 1e-14)
  expect_equal(object = as.numeric(x = score), expected = c(slope, -slope),
               tolerance = 1e-13)
})
