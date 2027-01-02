# Benchmark quadLik

Run these commands from the package directory with R, a C++17 GCC or Clang
toolchain, the package dependencies installed. The drivers
compile against the **installed headers**. Reinstall after changing the checkout.

```sh
R CMD INSTALL --preclean .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Rscript --vanilla benchmark/profile-genz-keister.R
Rscript --vanilla benchmark/matched-accuracy.R
```

The main sweep runs fixed and adaptive tensor and Genz–Keister
quadrature on mixed logit, Weibull, expected survival, the logit–Weibull
product, and the Poisson vignette. The first four cases use three and five
random effects. Poisson uses three. Output is written to `benchmark/results/`.
Pass another directory to both scripts to retain runs from different revisions.

- `accuracy.png` plots error against median runtime for the adaptive rules.
- `profile.csv` includes fixed and adaptive timings in microseconds, evaluation
  counts, likelihood and maximum absolute gradient errors, and the discrepancy
  between two fine tensor references. The gradient-model calls return both
  values and gradients. Poisson returns only the likelihood.
- `matched-accuracy.csv` gives the fastest measured adaptive setting per
  model and method at a target of 1e-7. It uses maximum gradient error for the
  first four models and likelihood error for Poisson. Missing times mean
  no sampled setting qualified. The reference discrepancy must also be below
  the target. Pass a directory and a different tolerance to
  `matched-accuracy.R` to repeat the comparison without rerunning the sweep.

Compare `tensor_full` with `nested_full` for repeated calls using prepared
rules. Both include mode finding. Use `nested_cold` for a fresh sparse grid
on each call, or `cached_full` and `cached_full_miss` for cache hits and misses.
For a phase breakdown, inspect `mode_curvature`, `tensor_grid` (batch traversal),
and `nested_build`. The Poisson-only CSV also gives nanoseconds per evaluated
point. For comparisons across revisions, use the same fixtures, compiler,
optimization flags, BLAS and thread counts.

## Example at matched accuracy

Single-threaded Linux runs (R 4.5.3) gave the following median times in
microseconds at 1e-7. Parentheses give the tensor order or sparse level.
These are the fastest **sampled** settings. The gradient models use five
effects and settings 1 through 12. A separate run for the Poisson example uses levels 1 through 16
with the intercept set to 0 and the slope set to 1.

| Model | Tensor | Prepared Genz–Keister |
| --- | ---: | ---: |
| Mixed logit | 1,757.2 (7) | 206.9 (7) |
| Expected survival | 2,759.3 (9) | Target missed |
| Poisson | 21.0 (7) | 9.1 (6) |

## Focused measurements

| Question | Command from the package directory |
| --- | --- |
| Did ordinary `integrate()` calls change between two versions? | `Rscript benchmark/bench-integrate.R /path/to/old/quadLik/include /path/to/new/quadLik/include` |
| What does constructing a sparse grid cost as dimension and level increase? | `Rscript benchmark/bench-grid-construction.R benchmark/results/builder.csv` |
| What happens when dimension changes at a fixed level? | `Rscript benchmark/bench-changing-dimension.R` |
| What does a warm cache lookup cost versus retaining a grid handle, with one or two workers? | `Rscript benchmark/bench-grid-cache.R` (OpenMP required) |
| What overhead do the pointer and Armadillo interfaces add for small kernels? | `Rscript benchmark/bench-armadillo.R` |
| How does the Poisson example behave over all 16 levels? | `Rscript benchmark/profile-poisson.R` |

`bench-integrate.R` measures the expected survival term and its gradient
with one or three random effects. It tests prepared Hermite and Genz–Keister
rules with and without adaptation. Each measurement times both versions
in both orders. The script checks that all outputs agree exactly and reports
the median and quartiles of the percentage change in time per call.

The package vignette includes runtime–error plots for Poisson and adaptive mixed
logit, and an independent Monte Carlo check of the Poisson likelihood.

## Compare products of positive likelihoods

Use the following commands from the package directory. Supply the path
to the psqn headers in `PSQN_INCLUDE`. The two executables use the same
ten Poisson factors, two random effects, full parameter Hessian and
order-12 Hermite rule. The first factor has loading 0.2 or 2. Each
adaptive call includes a new mode search.

```sh
work=$(mktemp -d)
git archive 1790f5f inst/include | tar -x -C "$work"
g++ -O3 -std=c++17 -DRAW_FACTORS -I"$work/inst/include" -I"$PSQN_INCLUDE" \
  benchmark/bench-product.cpp -larmadillo -lblas -o "$work/base"
g++ -O3 -std=c++17 -Iinst/include -I"$PSQN_INCLUDE" \
  benchmark/bench-product.cpp -larmadillo -lblas -o "$work/log"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript --vanilla benchmark/bench-product.R \
  "$work/base" "$work/log"
```

The driver alternates the order of the executables in 30 pairs.
It compares all 111 outputs and reports median microseconds per call
and quartiles of the paired time ratio. A ratio below one means the
log implementation was faster.

## Measure construction and reuse of a product

On Linux with GCC and GNU ld, set `PSQN_INCLUDE` to the psqn headers.
Use the same settings for BLAS and the compiler in both builds.
Run from the package directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=false
flags="-std=c++17 -O3 -Wall -pedantic -fopenmp -fno-elide-constructors"
libs="-Wl,--wrap=_Znwm,--wrap=posix_memalign -larmadillo -lblas"
g++ $flags -Iinst/include -I"$PSQN_INCLUDE" benchmark/bench-ownership.cpp $libs -o owning
./owning > owning.txt
```

For the pointer implementation, set `BASE_INCLUDE` to `quadLik/inst/include`
from commit `1da9b96`. Use the same benchmark source.

```sh
g++ $flags -DQUADLIK_BASELINE -I"$BASE_INCLUDE" -I"$PSQN_INCLUDE" \
  benchmark/bench-ownership.cpp $libs -o baseline
./baseline > baseline.txt
diff <(grep '^ ' baseline.txt) <(grep '^ ' owning.txt)
```

Each worker uses its own workspace and output buffer. The program measures
product construction, construction with Gaussian transformations and
integration with a prepared model. The runtime-sized products use a vector of
values or a vector of unique pointers. The survival cases copy or borrow
32 offsets, 32 weights and a 32-by-2 design matrix. Both cases move the
term into the same covariance transformation. Each worker warms
the workspace before timing. The table shows elapsed nanoseconds per
iteration and allocation counts and bytes per call on the first worker.
The linker counts calls from the executable to scalar `operator new` and
`posix_memalign`. It cannot count allocations within shared libraries.
The hexadecimal rows contain all 31 outputs from order-11 fixed and adaptive
GHQ. Compare them separately from the timings.

The candidate also moves a five-dimensional model that contains all
three built-in terms. The program stops if the move allocates storage
through either of the two functions.
