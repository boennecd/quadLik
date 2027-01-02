# From the package directory, pass the two quadLik include directories.
# Use one BLAS thread and the same compiler flags for both revisions.
headers <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = headers) == 2L)
compile <- function(path) {
  flags <- Sys.getenv(x = "PKG_CPPFLAGS")
  on.exit(Sys.setenv(PKG_CPPFLAGS = flags))
  include <- normalizePath(path = path, mustWork = TRUE)
  Sys.setenv(PKG_CPPFLAGS = paste(paste0("-I", shQuote(string = include)),
                                  "-fvisibility=hidden", flags))
  # Separate files keep both shared libraries loaded for paired measurements.
  src <- tempfile(fileext = ".cpp")
  code <- readLines(con = "benchmark/bench-integrate.cpp")
  # Use the adaptive wrapper declared by the headers under test.
  transform <- readLines(con = file.path(include, "quadLik/gaussian/transform.h"))
  if (!any(grepl(pattern = "adaptive_model", x = transform, fixed = TRUE)))
    code <- sub(pattern = "gaussian::adaptive_model", replacement = "gaussian::adaptive_problem",
                x = code, fixed = TRUE)
  writeLines(text = code, con = src)
  env <- new.env()
  Rcpp::sourceCpp(file = src, env = env)
  env$time_integrate
}
before <- compile(path = headers[1L])
after <- compile(path = headers[2L])

compare <- function(d, sparse, adapt) {
  run <- function(fun) fun(d = d, sparse = sparse, adapt = adapt)
  expected <- run(fun = before)$result
  time <- function(fun) {
    x <- run(fun = fun)
    stopifnot(identical(x = expected, y = x$result))
    x$us
  }
  # Reverse the order in each pair to limit the effect of changes in CPU speed.
  pairs <- replicate(n = 301L, expr = {
    a <- time(fun = before)
    b <- time(fun = after)
    b <- (b + time(fun = after)) / 2
    a <- (a + time(fun = before)) / 2
    c(a, b)
  })
  change <- 100 * (pairs[2L, ] / pairs[1L, ] - 1)
  data.frame(d, sparse, adapt, before_us = median(x = pairs[1L, ]),
             after_us = median(x = pairs[2L, ]), change_pct = median(x = change),
             q25 = quantile(x = change, probs = .25, names = FALSE),
             q75 = quantile(x = change, probs = .75, names = FALSE))
}
for (d in c(1L, 3L)) for (adapt in c(FALSE, TRUE)) for (sparse in c(FALSE, TRUE))
  print(x = compare(d = d, sparse = sparse, adapt = adapt), digits = 4)
