# Approximate integrals with quadLik

Start with the quantity the user wants. Examples include moments, marginal
predictions, survival probabilities and likelihoods. For a Gaussian expectation,
the rule supplies the standard normal density. For other measures, see the
custom `integrate_rule` interface in `quadLik/quadrature.h`.

## Decide what to keep

Try these approaches in order.

1. **Compute all requested quantities in one pass.** Increase `n_out()`
   and return one column per sum from `eval()`. Reuse calculations within
   each batch. Call `integrate()` once and let quadLik apply the weights.
   This is usually fastest and uses less memory because you can discard
   each batch after accumulating the sums. Signed outputs are valid.
2. **For EM and related algorithms, look for sufficient statistics.**
   If later trials need only a few moments or other weighted sums, compute
   them together in the E-step. Keep those summaries for the M-step.
3. **Save points and contributions only when later trials need them.**
   For example, if the optimizer chooses a new `alpha` for `exp(alpha*b)`,
   a fixed set of polynomial moments generally cannot give the expectation
   exactly. [Save the points and masses](#save-points-and-contributions-for-later-use)
   once in the E-step and reuse them for each trial.

For a scalar random effect b, compute the conditional likelihood L once per
node and return `L, L*b, L*b*b`. Keep adaptation based on L. If the integrals
are A, B and C with A positive and finite, the marginal likelihood is A,
the posterior mean is `B/A` and the posterior variance is `C/A - (B/A)^2`.
Use the raw sums for these ratios. Pass only the likelihood and its
derivatives to `log_likelihood()`.

These three sums suffice for any quadratic in b. For example, the M-step
can evaluate the posterior expectation of `(y - alpha*b)^2` as
`y*y - 2*y*alpha*B/A + alpha*alpha*C/A` for every trial `alpha`.

## Turn a mixed model into a likelihood

Write the conditional likelihood for one cluster given its random effects.
Include every observation that shares those effects. Let quadLik find the
mode, integrate over the random effects and compute covariance derivatives.

When a user describes a model and asks for a likelihood approximation,
give them a runnable function and an example. For estimation, provide the
marginal log likelihood, analytic gradient and full Hessian for all unknown
parameters, including covariance entries. Compute only the outputs the
caller needs at each step. Document the input shapes and parameter order.
Let the caller change the quadrature order for checks.
Check the parameter derivatives before fitting. For adaptive quadrature,
also check the log integrand. Keep both checks outside the fitting loop.

For model fitting and repeated predictions, use C++ by default. Put the
model and its Rcpp wrapper in one file, such as `model.cpp`. Compile it
once with `Rcpp::sourceCpp(file = "model.cpp")` before starting the
optimizer or prediction loop. Keep the data and optimizer in R.

For marginal predictions, have `eval()` return the conditional prediction
at each supplied random effect vector. Integrate over the random effects
and return one expectation per requested prediction on its original scale.

For maximum likelihood, call the compiled function once per trial parameter
vector and loop over the clusters in C++. For positive likelihoods,
supply the conditional log likelihoods and any requested parameter
derivatives in `eval_log()`. Use `quadLik::log_likelihood(rule, problem, workspace, d)`
to get the marginal log likelihood and the requested derivatives per cluster.

To estimate all coefficients and the covariance matrix, follow
[Estimate the coefficients and covariance together](#estimate-the-coefficients-and-covariance-together).
A single conditional likelihood can supply all the coefficient derivatives.
Use `likelihood_product` only if you implement the factors separately.

For a one-off fixed GHQ calculation in R, `quadLik::hermite_rule()` gives
you standard normal nodes and weights. You evaluate your function at
those nodes and take the weighted sum yourself.

## Find the interface

The installed Markdown guide shows how to write a batch callback, compile
it from R, check the derivatives and fit a model.

```r
system.file("quadLik.md", package = "quadLik", mustWork = TRUE)
```

For plots, open `vignette(topic = "quadLik", package = "quadLik")`.
Find the C++ interfaces under `system.file("include", package = "quadLik")`.
For `Rcpp::sourceCpp()`, use C++17 and these lines.

```cpp
// [[Rcpp::depends(quadLik, psqn, RcppArmadillo)]]
#include <quadLik.h>
```

## Choose the rule and whether to adapt it

For fixed quadrature, implement `n_vars()`, `n_out()` and a batch callback.
Use `eval_log()` for positive likelihoods. For signed functions or genuine
zeros with undefined log derivatives, implement ordinary `eval()` for the
whole integrand.

The base constructor selects the callback for the Gaussian rules. The
default constructor selects `eval()`. Pass a likelihood layout to select
`eval_log()`. You can implement both callbacks. If you supply only
`eval_log()` with a layout, quadLik computes the raw outputs for `eval()`.

- In low dimensions, try tensor Gauss-Hermite quadrature (GHQ) with
  `quadLik::gaussian::hermite{order}`. It uses `order^dimension` nodes.
- For likelihoods, start with **adaptive GHQ**.
  Centering and scaling the nodes around the mode often reduces the order
  needed for a given accuracy. Include the cost of adaptation in timings.
  Start with the default mode tolerance. If the mode search does not
  converge or the curvature factorization fails, `adaptive_model` uses
  the unadapted rule. Check the fit again at a higher order.
- If four or more dimensions remain after reduction, benchmark adaptive
  Genz-Keister against adaptive tensor GHQ early. Compare representative
  clusters and parameter values at the same accuracy for each output.
  Use `genz_keister{level}` for a single call or `genz_keister_cached{level}`
  for repeated calls in `quadLik::gaussian`. Warm the cache before timing
  repeated calls. Levels range from 1 to 16.
  You can adapt either grid. Signed weights can give nonpositive likelihoods.

Compare rules at the same accuracy. Refine the order or level until each
requested output stabilizes. For a sign-changing integrand, use a fixed rule
unless a smooth positive component can guide adaptation.

## Save points and contributions for later use

Use `quadLik::integrate_with_contributions()` to allocate and return
Armadillo objects. The fourth argument selects a zero-based output column
and defaults to zero. Pass any rule options after the column.

```cpp
auto saved = quadLik::integrate_with_contributions(rule, problem, workspace, 0);
```

Read all processed integrals from `saved.sums` (an `arma::vec`).
`saved.points` is an `arma::mat` with one row per point. The matching
contributions are in `saved.mass` (an `arma::vec`).

To supply or reuse your own buffers, use the equivalent pointer interface.

```cpp
auto const d = problem.n_vars();
auto const n = quadLik::n_points(rule, d);
std::vector<double> points(n*d), mass(n);
auto sums = quadLik::integrate(rule, problem, workspace,
                               quadLik::save_contributions(0, points, mass));
```

For raw buffers, use `save_contributions(0, x, x_size, w, w_size)` with sizes in
doubles. Supply separate buffers for the points, contributions and sums.
You can reuse them after you finish with the results.

- Read coordinate j of point i from `saved.points(i, j)` or
  `points[i + j*n]`. These are the coordinates the model received after
  adaptation and covariance scaling, before any offset you add in the model.
- `mass[i]` includes the rule weight and all corrections to the selected
  output. Its sum over i gives the raw integral before `post_process()`.
  Even with a log layout, each saved mass must fit on the raw scale.
  The call returns the usual processed sums. To get the original rule
  weights, integrate a constant one without transformations.
- For a likelihood in column zero, divide the masses by their positive,
  finite sum to get posterior weights. Keep the signs of sparse weights.
  Hold both the points and posterior weights fixed throughout the M-step.

The buffers use `n*(d+1)` doubles per subject. At tensor order 15 in five
dimensions, retaining points and masses for 1,000 subjects takes about
34 GiB. **Batching limits temporary storage only.** If the buffers are too
large, integrate `L*h` for each trial function h and divide by A. Keep the
E-step likelihood, Gaussian distribution and adaptive transformation fixed.
For repeated sparse integrations, pass a prepared grid or dereference a
cached grid handle.

## Plan each cluster before you integrate

1. Write the conditional log likelihood as a sum. Include each observation's
   support and normalization. Specify the link and the meaning of each parameter.
   Evaluate log probabilities directly. Omit terms that do not apply to an observation.
2. Combine all factors that share random effects **before** integration.
   Stack the rows of the fixed and random designs in the same predictor order.
   Write the predictors as `X beta + Z u`, where `u ~ N(0, Sigma)`.
3. Count the active predictor rows q. One predictor per observation gives
   `q = m` for m observations. With several predictors per observation,
   count only those that enter the likelihood.
   For K random effects, use `q < K` to decide when to integrate over
   `v = Z u` with covariance `S = Z Sigma Z'` and identity random design.
   Check row rank first. If rows are dependent,
   use a full row rank basis B with `Z = A B`. Integrate with design A and
   `S = B Sigma B'`. Alternatively, keep the original coordinates.
   Never add jitter to change the model. Skip integration if Z is zero.
4. Independently, if X has fewer rows than columns, differentiate with respect
   to `eta = X beta` with identity fixed design. Otherwise use beta directly.
   Make both decisions per cluster. Save the linear maps for the derivatives.

## Aggregate repeated terms before visiting the nodes

Look for sums you can compute once per cluster. If several rows contribute
`a_i * h(u)` to the conditional log likelihood, compute `sum(a_i)` once
and multiply it by `h(u)` at each node. Apply this to each part of the
likelihood separately. The model code knows which rows share a function
of the random effects.

For example, consider Poisson counts with log means `eta_i + z' u`.
Within a group with the same loading z, put `t = z' u`. The group's
conditional log likelihood is

```text
C + D * t - H * exp(t)
C = sum(y_i * eta_i - log(y_i!))
D = sum(y_i)
H = sum(exp(eta_i))
```

If z is fixed, form the groups and compute D once when preparing the data.
If `eta_i = x_i' beta`, recompute C and H once per group for each trial
beta. Keep C even though it is constant in u. For the gradient
and Hessian of H, sum `exp(eta_i) * x_i` and `exp(eta_i) * x_i * x_i'`
in the same pass. Reuse the summaries in `eval()` and in mode finding.

Check the algebra before grouping. For a logit term
`log(1 + exp(eta_i + t))`, sharing z alone is insufficient. Combine
identical predictor patterns, or keep those terms separate. Check the
value and derivatives against a direct row loop at several parameter
vectors. Include setup time when comparing implementations.

## Return likelihood derivatives at each node

Derive from `quadLik::arma_integrand` or `quadLik::integrand`.
Pass a `quadLik::likelihood_outputs` layout to the base constructor.
Return one row per node from `eval_log()`. Count only the p conditional
parameters here. The covariance wrapper adds its own derivatives.

| Columns in `eval_log()`, in order | `n_out()` | Layout |
|---|---|---|
| Log likelihood | `1` | Either |
| Log likelihood and score | `1 + p` | `value_gradient` |
| Log likelihood, score and full log Hessian | `1 + p + p*p` | `value_gradient_hessian` |

For an objective evaluation, stop after the first column. For a BFGS
gradient evaluation, stop after the score. If you need the Hessian,
write it in column-major order and include both mixed blocks.
Use the same interface for each factor.
For the pointer interface, write entry j for node i at `out[i + n*j]`
with n nodes and zero-based indices. See the worked examples in `quadLik.md`.

quadLik adds the log factors, the adaptive correction and any fixed-reference
density ratio before it exponentiates. The ordinary covariance transform
needs no density ratio. For `log_likelihood()`, quadLik uses one scale for
the likelihood and all derivatives. It applies the signed weights separately.
For `integrate()` and saved contributions, the raw node values must fit in
a double. Both paths assume that the score products and the contributions
on the chosen scale fit in a double. A node whose scaled likelihood rounds
to zero contributes zero to all derivatives.
Do not multiply the scores by f or add the outer product in `eval_log()`.

To fit the mode with BFGS, supply three callbacks even for a value alone.
Implement `log_integrand()`, `log_integrand_grad_wrt_point()` (value and
gradient) and `log_integrand_hess_wrt_point()`.
Differentiate the conditional log likelihood with respect to the random
effects u, or the reduced variables v if you changed coordinates. These
derivatives help locate the mode and scale the quadrature nodes.
The derivatives in `eval_log()` are with respect to the model parameters.

For repeated calls at the same parameters, fit one
`quadLik::gaussian::adaptive_transform map(model, workspace)` per contribution.
If `map.status()` differs from `adaptation_status::success`, the rule uses
fixed nodes. Check accuracy at a higher order in that case. If you already
have the mode and lower triangular factor, use `adaptive_transform map(mu, L)`.
This constructor skips the mode search and needs no point derivatives.

Use `adaptive_model(other_model, map)` for a different output count in
the same coordinates. The wrapper copies the transform and uses the
layout of `other_model`. To borrow the transform, pass `std::cref(map)`
and keep it alive and unchanged at a stable address through integration.
You can also reuse the transform returned by
`adapted.transform()` after fitting `adaptive_model adapted(model, workspace)`.
Both fitting constructors accept `adaptive_options` as a third argument.
Return the conditional outputs in `eval_log()`. Use `log_likelihood()` with
the rule and wrapper to keep the result on the log scale. quadLik handles
the node transformation and weights.

## Keep the model and workspace valid

Products and Gaussian wrappers own their models by default. Pass a temporary
or use `std::move(model)` to transfer ownership. Passing a named object
copies it. Use `auto` for the return type of a factory.

For example, return a product under a Gaussian distribution as follows.
Both factories must return factors that own their data and supply the
same log layout in `eval_log()`.

```cpp
auto make_model(const arma::mat &S) {
  constexpr auto layout = quadLik::likelihood_outputs::value_gradient_hessian;
  auto cluster = quadLik::integrands::likelihood_product(
    layout, make_first(), make_second());
  return quadLik::gaussian::rescale_problem(S, std::move(cluster), layout);
}
```

If the number of factors depends on the data, pass a vector of values.
For different factor types, move a vector of
`std::unique_ptr<quadLik::integrand>` into the product.

Use `std::cref(model)` to borrow a live object, including a
`const quadLik::integrand &` parameter. Keep its address and dimensions
fixed. Never return a wrapper that borrows a local object.

Choose how your integrand stores its data. A factory can return a model
that owns copies of the input arrays. For one evaluation, your integrand
can hold references to the caller's arrays. Moving it into a wrapper
preserves those references. Keep the arrays and their backing memory
alive and unchanged until integration finishes.

For each trial parameter vector, update the conditional model and rebuild
the Gaussian wrappers. The covariance determines the scaling. The current
likelihood and covariance determine the adaptive mode and curvature.

Create one `quadLik::simple_mem_stack<double> workspace;` per worker
outside the cluster loop. Reuse it across clusters. Each call changes
the workspace as it allocates and releases temporary buffers. Sharing
one workspace between concurrent calls can corrupt those buffers.

## Estimate the coefficients and covariance together

For `u ~ N(m, S)`, use `rescale_problem` with `v = u - m`. In a predictor
`eta + Z u`, add the fixed offset `Z m` to `eta` if `Z` and `m` are known.
The contribution to the score for `m` is `Z'` times the score for `eta`.
If `Z` depends on parameters, differentiate the offset too.
For a general integrand, evaluate `f(m + v)` in all callbacks.

A single conditional model can estimate all covariance entries across
independent clusters if the data distinguish the random effects.

For example, suppose every row of Z in every cluster is `(1, 1)`.
Each predictor then contains the same sum `b = u1 + u2` within a cluster.
For centered Gaussian effects, b has mean zero and variance
`S11 + 2*S21 + S22`. Both `(S11, S21, S22) = (1, 0, 1)` and
`(0.5, 0.25, 1)` give variance 2. They give the same marginal likelihood
for every possible sample. More clusters with this design cannot separate
the three entries. Check the design across all clusters. For example,
paired observations with rows `(1, 0)` and `(0, 1)` let the two effects
enter separately.

If S enters only through the Gaussian distribution, the conditional
model needs no derivatives with respect to S. At each optimizer step,
construct the current positive definite covariance S. For each cluster,
evaluate the conditional model with the current coefficients.
`rescale_problem` adds the covariance score. If you request the Hessian,
it also adds the covariance block and both coefficient–covariance blocks.

Use your conditional model as `cluster` in the following code.
This example requests the log likelihood, score and full log Hessian.

```cpp
using namespace quadLik::gaussian;
constexpr auto layout = quadLik::likelihood_outputs::value_gradient_hessian;
rescale_problem model(S, std::move(cluster), layout);
adaptive_model adapted(std::cref(model), workspace);
auto result = quadLik::log_likelihood(hermite{order}, adapted, workspace,
                                      model.n_parameters());
```

For separate factors, construct `cluster` as follows before you call
`rescale_problem`. Use the same random effect coordinates for both factors.
Each factor must use the same log layout. Supply its log derivatives
directly in `eval_log()`. The product keeps the parameter blocks in factor order.
Apply the Gaussian transformation once to the product.

```cpp
quadLik::integrands::likelihood_product cluster(layout, first, second);
```

Sum the log contributions in common parameter coordinates. For example,
with two distinct coefficients and two random effects, the order is
`beta1, beta2, S11, S21, S22`. In R, `result[1]`
is the log likelihood, `result[2:6]` is the gradient and
`matrix(data = result[7:31], nrow = 5L)` is the Hessian.
Negate all three for a minimizer. If the optimizer uses other coordinates,
apply the chain rule described below.

For fixed GHQ, pass `model` directly. For a sparse grid, substitute
`genz_keister_cached{level}` for `hermite{order}`. If S is known and you
only need the conditional parameters, use `rescale_problem model(S, cluster)`
and pass the conditional parameter count to `log_likelihood()`.

With an explicit layout and K random effects, `model.n_parameters()`
returns d = p + K(K+1)/2.
The first p parameters are the conditional parameters in factor order.
Map repeated coefficients to their shared parameter with the Jacobian below.
Next come `S[lower.tri(x = S, diag = TRUE)]` in column order. For K = 2 these are
S11, S21 and S22. The S21 derivative already accounts for both symmetric
entries. The full d by d Hessian includes both mixed blocks.

For BFGS, use `quadLik::likelihood_outputs::value_gradient` in the model,
the product and the covariance wrapper. For the objective alone, return
one column and use `rescale_problem model(S, cluster)` to omit covariance
derivatives. Keep the positive parameter count in `log_likelihood()`.

The wrapper assumes that S enters only through the Gaussian distribution.
If the conditional likelihood also uses S directly, expose that dependence
as conditional parameters and apply the chain rule.

## Transform the integrated result

Use the C++ helpers in `quadLik/likelihood.h` after integration. They check
the likelihood and handle numerical extremes in the Hessian. Supply the
number d of local parameters, including the unique covariance entries.

- Prefer `quadLik::log_likelihood(rule, problem, workspace, d)` for a positive
  likelihood. It restores the shift once in the log likelihood, even when
  the raw integral would underflow. Add these results directly across clusters.
- For an existing positive, finite raw vector from `integrate()`, call
  `quadLik::log_likelihood(result.data(), result.size(), d)` once, in place.
- For independent clusters in the same parameter coordinates, initialize a
  separate vector `total` to zero. Call
  `quadLik::add_log_likelihood(total.data(), raw.data(), raw.size(), d)`
  for each **raw** integral. This helper transforms and adds in one step.
- When the cluster uses local coordinates, transform with `log_likelihood()`
  first. Map its derivatives back as shown below. Then sum the mapped results.

For integrated outputs L, D and Q, the transform gives `log L`,
`g = D / L` and `H = Q / L - g g'`.

For `S = B Sigma B'`, form one Jacobian column per unique entry of Sigma.
Set E to zero except for a one at that entry and its reflection. Set a
diagonal entry only once. The column is the lower triangle of `B E B'`
in column order. Here B is Z for the full row rank reduction.
Combine this Jacobian with X for eta in a block diagonal matrix J.
Use identity blocks for unchanged parameters. Return `J' g` and `J' H J`.
A nonlinear map such as a log Cholesky parameterization also needs
the second derivatives of the map.

## Run both derivative checks before fitting

Use several parameter vectors with correlated positive definite covariances.
Keep each perturbed covariance positive definite. The checks are independent.

1. For adaptive quadrature, call `check_adaptive_derivatives()` on the model
   before adaptation. It checks the log integrand and its derivatives with
   respect to the random effects. Include zero and nonzero standardized points.
2. Call `check_parameter_derivatives()` for fixed or adaptive quadrature.
   It checks the gradient and optional Hessian against finite differences
   of the first output of `integrate_at`. By default, it checks only the
   integral.

`theta` contains the parameter values at which you want to check derivatives.
For joint estimation, start with the conditional coefficients `beta`.
Append the lower triangle of S in column order. For two coefficients and
two random effects, use `{beta[0], beta[1], S(0,0), S(1,0), S(1,1)}`.

The checker perturbs `theta` and calls two functions that you supply.
`make_problem(x)` builds the model for each trial vector x.
For `integrate_at(problem)`, return the marginal log likelihood and its
derivatives from `quadLik::log_likelihood()` or the raw outputs from
`quadLik::integrate()`. Prefer the log scale for small likelihoods.
If a raw likelihood rounds to zero, its derivatives can also round to
zero and hide an error.

Construct `adaptive_model` inside this function. Its constructor finds
the mode and uses the local curvature to set the spread of the nodes
for that trial model.

Return the transformed model directly. In this example, `Cluster` copies
the coefficients and owns its input data. The adaptive wrapper can borrow
the trial model because the checker keeps it alive during integration.

```cpp
using namespace quadLik::gaussian;
constexpr auto layout = quadLik::likelihood_outputs::value_gradient_hessian;
const std::size_t p = beta.size();
std::vector<double> theta(beta.begin(), beta.end());
for (std::size_t j = 0; j < S.n_cols; ++j)
  for (std::size_t i = j; i < S.n_rows; ++i)
    theta.push_back(S(i,j));

auto make_problem = [&](const std::vector<double>& x) {
  arma::mat T = S;
  std::size_t k = p;
  for (std::size_t j = 0; j < T.n_cols; ++j)
    for (std::size_t i = j; i < T.n_rows; ++i)
      T(i,j) = T(j,i) = x.at(k++);
  return rescale_problem(T, Cluster(arma::vec(x.data(), p), data), layout);
};
auto integrate_at = [&](const quadLik::integrand& problem) {
  adaptive_model adapted(std::cref(problem), workspace);
  return quadLik::log_likelihood(hermite{order}, adapted, workspace, theta.size());
};
std::vector<std::vector<double>> points{
  std::vector<double>(S.n_rows, 0.), std::vector<double>(S.n_rows, .25)
};
auto model = make_problem(theta);
auto mode = check_adaptive_derivatives(model, points, workspace);
auto joint = check_parameter_derivatives(make_problem, integrate_at, layout,
                                         theta, workspace);
```

Require both `mode.passed()` and `joint.passed()`. Inspect `.failures` for the
source, order, point, component and values. For fixed quadrature, omit
the mode check and integrate `problem` directly.
A large constant log offset can make second differences sensitive to roundoff.
For example, near a log likelihood of -1000, compare the default step of
0.001 with 0.0625. Keep all perturbed parameters valid and check that
the numerical Hessian stabilizes as you vary the step.

To check the parameter derivatives at individual nodes as well, pass
`points` after `workspace`. The point check uses `eval_log()` for a log
layout and `eval()` otherwise, independently of the scale of the integral.
This can reveal errors that cancel during integration.
When you vary covariance entries, use `rescale_problem(T, inner, layout, S)`
for this check. Keep the reference covariance S fixed as T changes. This
keeps the random effects at each node fixed. The Gaussian density ratio
accounts for the change in covariance.

Check the final log likelihood derivatives independently with finite differences
in the original coordinates. Exercise both dimension choices and mixed blocks.
Compare values, gradients and Hessians as you refine the rule.

## Optional simulation check for a fitted model

Simulate many independent clusters from known parameters. Use enough
observations and design variation to identify all parameters. Start each
fit at the true values. Repeat with new samples. Report convergence counts,
mean estimates, bias and Monte Carlo standard errors. Check the fits with
a finer rule to distinguish quadrature error from sampling variation.
