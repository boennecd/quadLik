# Run from the package root in a fresh R process for each installation.
# R_LIBS=/path/to/library Rscript --vanilla benchmark/bench-adaptation.R
source(file = "benchmark/mixed-logit-fixtures.R", local = TRUE)
Rcpp::sourceCpp(file = "benchmark/profile-genz-keister.cpp")
message("Headers from ", find.package(package = "quadLik"))

# Keep the first d non-reference categories and their observed outcomes.
for (d in 1:2) {
  keep <- fixture$categories <= d
  rows <- seq_len(length.out = d)
  data <- profile_integrand(
    name = "logit", eta = fixture$eta[rows, keep, drop = FALSE],
    Sigma = fixture$Sigma[rows, rows, drop = FALSE],
    categories = fixture$categories[keep], coarse = 31L, fine = 41L,
    orders = 9L, repeats = 1001L)
  stages <- c("mode_curvature", "tensor_adaptive", "tensor_full",
              "nested_adaptive", "nested_full")
  data <- data[data$stage %in% stages, ]
  stats <- aggregate(x = data[c("us", "value_error", "gradient_error")],
                     by = data["stage"], FUN = median)
  print(x = data.frame(dimension = d, stats), row.names = FALSE)
}
