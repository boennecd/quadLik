# Pass the baseline and candidate executable paths, in that order.
paths <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = paths) == 2L)
run <- function(path) {
  lines <- system2(command = path, stdout = TRUE)
  result <- as.matrix(x = read.table(text = lines))
  stopifnot(all(dim(x = result) == c(4, 112)), all(is.finite(x = result)))
  result
}
ratios <- matrix(data = NA_real_, nrow = 4L, ncol = 30L)
raw <- log_time <- ratios
for (i in seq_len(length.out = ncol(x = ratios))) {
  order <- if (i %% 2L) 1:2 else 2:1
  trials <- lapply(X = paths[order], FUN = run)[order]
  difference <- max(abs(x = trials[[1]][, -1] - trials[[2]][, -1]))
  stopifnot(difference < 1e-11)
  raw[, i] <- trials[[1]][, 1]
  log_time[, i] <- trials[[2]][, 1]
  ratios[, i] <- log_time[, i] / raw[, i]
}
print(x = data.frame(
  loading = rep(x = c(.2, 2), each = 2L), adaptive = c(FALSE, TRUE),
  raw_us = apply(X = raw, MARGIN = 1L, FUN = median),
  log_us = apply(X = log_time, MARGIN = 1L, FUN = median),
  t(x = apply(X = ratios, MARGIN = 1L, FUN = quantile, probs = c(.25, .5, .75)))))
print(x = difference)
