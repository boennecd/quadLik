test_that(desc = "C++ unit tests pass", code = {
  expect_cpp_tests_pass(package = "quadLik")
})

test_that(desc = "native calls require registered symbols", code = {
  dll <- getLoadedDLLs()[["quadLik"]]
  expect_false(object = dll[["dynamicLookup"]])
  expect_true(object = dll[["forceSymbols"]])
})
