// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_DETAIL_TRANSFORM_IMPL_H
#define QUADLIK_GAUSSIAN_DETAIL_TRANSFORM_IMPL_H


namespace quadLik::gaussian {

inline adaptive_problem::mode_problem::mode_problem
  (integrand const &problem, simple_mem_stack<double> &mem):
  problem{problem}, mem{mem} { }

inline double adaptive_problem::mode_problem::func(double const *val){
  double out{};
  for(PSQN::psqn_uint i = 0; i < size(); ++i)
    out += val[i] * val[i];
  out /= 2;
  simple_mem_stack<double>::scope callback_memory(mem);
  out -= problem.log_integrand(val, mem);
  return out;
}

inline double adaptive_problem::mode_problem::grad
  (double const * __restrict__ val, double * __restrict__ gr){
  simple_mem_stack<double>::scope callback_memory(mem);
  double const out{-problem.log_integrand_grad(val, gr, mem)};

  double extra_term{};
  for(PSQN::psqn_uint i = 0; i < size(); ++i){
    extra_term += val[i] * val[i];
    gr[i] = val[i] - gr[i];
  }
  extra_term /= 2;

  return out + extra_term;
}

inline void adaptive_problem::mode_problem::hess(double const *val, double *out){
  simple_mem_stack<double>::scope callback_memory(mem);
  problem.log_integrand_hess(val, out, mem);
  size_t const n = size();
  std::transform(out, out + n * n, out, [](double x){ return -x; });
  for(size_t i = 0; i < n; ++i)
    out[i + i * n] += 1;
}

inline bool adaptive_transform::valid_factor() const {
  if(!L.is_finite() || !L.is_trimatl()) return false;
  for(size_t j = 0; j < n_vars(); ++j)
    if(L(j,j) <= 0.) return false;
  return true;
}

inline adaptive_transform::adaptive_transform(arma::vec const &mode, arma::mat const &lower_factor):
  mu(mode), L(lower_factor) {
  if(!n_vars() || n_vars() > std::numeric_limits<int>::max() || !mu.is_finite() ||
     L.n_rows != n_vars() || L.n_cols != n_vars() || !valid_factor())
    throw std::invalid_argument("Supply a finite mode and matching lower triangular factor with positive diagonal");
  for(size_t j = 0; j < n_vars(); ++j)
    log_jacobian += std::log(L(j,j));
}

namespace detail {
inline bool factor_adaptive_covariance(arma::mat &L, arma::mat const &cov) {
  // Unroll the two Cholesky steps when at least half the second variance
  // remains after subtraction. Leave stronger correlations to LAPACK.
  if(cov.n_rows == 2 && cov(0,0) > 0. && cov(1,1) > 0.) {
    double const x = std::sqrt(cov(0,0)), y = cov(1,0) / x;
    if(y*y <= .5 * cov(1,1)) {
      L.set_size(2, 2);
      L(0,0) = x;
      L(1,0) = y;
      L(0,1) = 0.;
      L(1,1) = std::sqrt(cov(1,1) - y*y);
      return true;
    }
  }
  return arma::chol(L, cov, "lower");
}
} // namespace detail

inline adaptive_transform::adaptive_transform(
    integrand const &problem, simple_mem_stack<double> &mem,
    double rel_eps, PSQN::psqn_uint max_it, double c1, double c2, double gr_tol) {
  size_t const d = problem.n_vars();
  if(!d || d > std::numeric_limits<int>::max() ||
     d > std::vector<double>().max_size() / (2*d))
    throw std::invalid_argument("Invalid dimension for Gaussian adaptation");

  simple_mem_stack<double>::scope scratch(mem);
  adaptive_problem::mode_problem objective(problem, mem);
  mu.zeros(d);
  auto const fit = PSQN::bfgs(objective, mu.memptr(), mem.get(PSQN::bfgs_n_wmem(d)),
                              rel_eps, max_it, c1, c2, 0L, gr_tol);
  if(fit.info != PSQN::info_code::converged || !std::isfinite(fit.value) || !mu.is_finite())
    state = adaptation_status::optimizer_failure;
  else if(d == 1) {
    double precision;
    objective.hess(mu.memptr(), &precision);
    if(precision > 0. && std::isfinite(precision)) {
      L.set_size(1, 1);
      L[0] = std::sqrt(1. / precision);
      log_jacobian = std::log(L[0]);
      return;
    }
    state = adaptation_status::invalid_curvature;
  } else {
    arma::mat H(mem.get(2*d*d), d, d, false), inverse(H.end(), d, d, false);
    objective.hess(mu.memptr(), H.memptr());
    if(H.is_finite() && (H.is_symmetric() || H.is_symmetric(1e-12)) &&
       arma::inv_sympd(inverse, H) && inverse.is_finite() &&
       detail::factor_adaptive_covariance(L, inverse) && L.is_finite()) {
      for(size_t j = 0; j < d; ++j)
        log_jacobian += std::log(L(j,j));
      return;
    }
    state = adaptation_status::invalid_curvature;
  }
  mu.zeros();
  L.eye(d, d);
}

inline void adaptive_transform::apply(double const *x, size_t n, double *u,
                                      double *log_weights) const {
  if(!n) return;
  if(!x || !u || !log_weights || !n_vars() || n > std::numeric_limits<int>::max() ||
     n > std::vector<double>().max_size() / n_vars())
    throw std::invalid_argument("Invalid Gaussian transform batch");

  if(n_vars() == 1) {
    for(size_t i = 0; i < n; ++i) {
      u[i] = mu[0] + L[0]*x[i];
      log_weights[i] = log_jacobian + .5*(x[i]*x[i] - u[i]*u[i]);
    }
    return;
  }

  // With one node per row, multiply X on the right by L'.
  std::copy_n(x, n*n_vars(), u);
  int const rows = n, cols = n_vars();
  constexpr double one = 1.;
  constexpr char right = 'R', lower = 'L', transpose = 'T', nonunit = 'N';
  quadLik::detail::triangular_multiply(
    &right, &lower, &transpose, &nonunit, &rows, &cols, &one, L.memptr(), &cols, u, &rows);

  std::fill_n(log_weights, n, log_jacobian);
  for(size_t j = 0; j < n_vars(); ++j)
    for(size_t i = 0; i < n; ++i) {
      size_t const k = i + n*j;
      u[k] += mu[j];
      log_weights[i] += .5*(x[k]*x[k] - u[k]*u[k]);
    }
}

inline adaptive_problem::adaptive_problem(
    integrand const &problem, simple_mem_stack<double> &mem,
    double rel_eps, PSQN::psqn_uint max_it, double c1, double c2, double gr_tol):
  problem(problem), mapping(problem, mem, rel_eps, max_it, c1, c2, gr_tol) {}

inline adaptive_problem::adaptive_problem(integrand const &problem, adaptive_transform const &transform):
  problem(problem), mapping(transform) {
  if(problem.n_vars() != mapping.n_vars())
    throw std::invalid_argument("Gaussian transform dimension differs from the problem");
}

template<bool Save>
inline void adaptive_problem::eval_impl(
    double const *points, size_t n, double * __restrict__ outs,
    simple_mem_stack<double> &mem, double *saved, size_t stride) const {
  simple_mem_stack<double>::scope scratch(mem);
  double *u = mem.get(n*(n_vars()+1)), *weights = u + n*n_vars();
  mapping.apply(points, n, u, weights);
  {
    simple_mem_stack<double>::scope callback_memory(mem);
    if constexpr(Save)
      problem.eval_with_points(u, n, outs, mem, saved, stride);
    else
      problem.eval(u, n, outs, mem);
  }
  for(size_t i = 0; i < n; ++i)
    weights[i] = std::exp(weights[i]);
  for(size_t j = 0; j < n_out(); ++j)
    for(size_t i = 0; i < n; ++i)
      outs[i+j*n] *= weights[i];
}

inline void adaptive_problem::post_process
  (double *res, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope callback_memory(mem);
  problem.post_process(res, mem);
}

namespace detail {
inline arma::mat const &checked_covariance(arma::mat const &S, size_t k) {
  if(!k || S.n_rows != k || S.n_cols != k || !S.is_finite() || !S.is_symmetric(1e-12))
    throw std::invalid_argument("Supply a finite symmetric covariance matching the random effects");
  return S;
}

// Accumulate g(R' z) * z z' using one column for each symmetric pair.
// Apply the triangular solves once per integral, outside the node loop.
inline void weighted_moments(double const *points, size_t n, size_t k,
                             double const *value, double *out) {
  for(size_t j = 0; j < k; ++j)
    for(size_t i = j; i < k; ++i)
      for(size_t r = 0; r < n; ++r)
        *out++ = value[r] * points[r+j*n] * points[r+i*n];
}

inline void covariance_gradient(double *res, double integral, arma::mat const &Sigma_chol) {
  // For S = R' R, transform (E[g z z'] - E[g] I)/2 by R^-1 and R^-T.
  size_t const k = Sigma_chol.n_cols;
  arma::mat outer_int(k, k);
  auto moment = res;
  for(size_t j = 0; j < k; ++j) {
    outer_int(j,j) = (*moment++ - integral) / 2;
    for(size_t i = j + 1; i < k; ++i)
      outer_int(i,j) = outer_int(j,i) = *moment++ / 2;
  }
  arma::mat const lhs = arma::solve(
    arma::trimatu(Sigma_chol), arma::solve(arma::trimatu(Sigma_chol), outer_int).t());
  for(size_t j = 0; j < k; ++j)
    for(size_t i = j; i < k; ++i)
      *res++ = i == j ? lhs(i,j) : lhs(i,j) + lhs(j,i);
}

} // namespace detail

inline double rescale_problem::log_ratio(double const *x, size_t stride, double *gradient) const {
  if(correction.is_empty()) return 0.;
  double result = offset;
  for(size_t j = 0; j < n_vars(); ++j) {
    double value = 0.;
    for(size_t i = 0; i < n_vars(); ++i)
      value += correction(i,j)*x[i*stride];
    if(gradient) gradient[j] += value;
    result += .5*x[j*stride]*value;
  }
  return result;
}

inline rescale_problem::rescale_problem(arma::mat const &S, integrand const &inner):
  Sigma_chol(arma::chol(detail::checked_covariance(S, inner.n_vars()))),
  inner_problem(inner), width(inner.n_out()) {
  if(!width) throw std::invalid_argument("The conditional model has no output");
}

inline rescale_problem::rescale_problem(arma::mat const &S, integrand const &inner,
                                        likelihood_outputs layout):
  rescale_problem(S, inner) {
  set_layout(layout);
  if(second) prepare_scores(S, S);
}

inline rescale_problem::rescale_problem(arma::mat const &S, integrand const &inner,
                                        likelihood_outputs layout, arma::mat const &reference):
  rescale_problem(reference, inner) {
  set_layout(layout);
  prepare_scores(S, reference);
}

inline void rescale_problem::set_layout(likelihood_outputs layout) {
  p = likelihood_detail::parameter_count(width, layout);
  d = p + n_vars()*(n_vars()+1)/2;
  width = likelihood_detail::output_count(d, layout);
  second = layout == likelihood_outputs::value_gradient_hessian;
}

inline void rescale_problem::prepare_scores(arma::mat const &S, arma::mat const &reference) {
  // For z ~ N(0,I), v = R' z and a = inverse(S) v = score_map z.
  auto const &R = Sigma_chol;
  if(&reference == &S || arma::approx_equal(detail::checked_covariance(S, n_vars()), reference, "absdiff", 0.)) {
    score_map = arma::inv(arma::trimatu(R));
    precision = score_map * score_map.t();
  } else {
    arma::mat const U = arma::chol(S);
    arma::mat const inverse = arma::inv(arma::trimatu(U));
    precision = inverse * inverse.t();
    score_map = precision * R.t();
    correction = arma::eye<arma::mat>(n_vars(), n_vars()) - R * score_map;
    offset = arma::accu(arma::log(R.diag()) - arma::log(U.diag()));
  }
}

template<bool Save>
inline void rescale_problem::eval_impl
  (double const *points, size_t const n_points, double * __restrict__ outs,
   simple_mem_stack<double> &mem, double *saved, size_t stride) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ us{mem.get(n_points * n_vars())};


  // do the matrix product points.chol(Sigma)
  std::copy(points, points + n_points * n_vars(), us);
  {
    int const m = n_points, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, Sigma_chol.memptr(), &n,
       us, &m);
  }

  {
    simple_mem_stack<double>::scope callback_memory(mem);
    if constexpr(Save)
      inner_problem.eval_with_points(us, n_points, outs, mem, saved, stride);
    else
      inner_problem.eval(us, n_points, outs, mem);
  }
  if(!d) return;
  if(second) eval_derivatives<true>(points, n_points, outs, mem);
  else if(!score_map.is_empty()) eval_derivatives<false>(points, n_points, outs, mem);
  else detail::weighted_moments(points, n_points, n_vars(), outs, outs + n_points*(1+p));
}

template<bool Hessian>
void rescale_problem::eval_derivatives(double const *points, size_t n, double *out,
                                       simple_mem_stack<double> &mem) const {
  // Widen the conditional Hessian in place, before writing the new gradient.
  // Descending columns protect the source when the blocks overlap.
  if constexpr(Hessian)
    for(size_t j = p; j-- > 0;) {
      auto src = out + n*(1+p+j*p);
      std::copy_backward(src, src + n*p, out + n*(1+d+j*d+p));
    }

  simple_mem_stack<double>::scope scratch(mem);
  auto a = mem.get(n_vars());
  auto score = mem.get(d-p);
  auto const &P = precision;
  for(size_t row = 0; row < n; ++row) {
    auto gradient = [&](size_t j) -> double& { return out[row + n*(1+j)]; };
    auto H = [&](size_t i, size_t j) -> double& { return out[row + n*(1+d+i+j*d)]; };
    if(!correction.is_empty()) {
      double const ratio = std::exp(log_ratio(points + row, n));
      out[row] *= ratio;
      for(size_t j = 0; j < p; ++j) {
        gradient(j) *= ratio;
        if constexpr(Hessian)
          for(size_t i = 0; i < p; ++i) H(i,j) *= ratio;
      }
    }
    for(size_t i = 0; i < n_vars(); ++i) {
      a[i] = 0.;
      for(size_t j = 0; j < n_vars(); ++j)
        a[i] += score_map(i,j)*points[row+n*j];
    }
    // A single off-diagonal parameter changes both symmetric entries.
    size_t e = 0;
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t i = j; i < n_vars(); ++i, ++e) {
        double const w = i == j ? .5 : 1.;
        score[e] = w*(a[i]*a[j] - P(i,j));
        gradient(p+e) = out[row]*score[e];
        if constexpr(Hessian) {
          for(size_t b = 0; b < p; ++b)
            H(b,p+e) = H(p+e,b) = gradient(b)*score[e];
          // Differentiate the Gaussian score using dP = -P (dS) P.
          size_t f = 0;
          for(size_t l = 0; l <= j; ++l)
            for(size_t k = l; k < n_vars() && f <= e; ++k, ++f) {
              double const v = k == l ? .5 : 1.;
              double const curvature = w*v*(
                P(i,k)*P(j,l) + P(i,l)*P(j,k)
                - (P(i,k)*a[l] + P(i,l)*a[k])*a[j]
                - (P(j,k)*a[l] + P(j,l)*a[k])*a[i]);
              H(p+e,p+f) = H(p+f,p+e) = out[row]*(curvature + score[e]*score[f]);
            }
        }
      }
  }
}

inline double * rescale_problem::rescale
  (double const *point, simple_mem_stack<double> &mem) const {
  double * const __restrict__ u{mem.get(n_vars())};

  std::copy(point, point + n_vars(), u);
  {
    int const m = 1, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, Sigma_chol.memptr(), &n,
       u, &m);
  }
  return u;
}

inline double rescale_problem::log_integrand
  (double const *point, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  return inner_problem.log_integrand(u, mem) + log_ratio(point, 1);
}

inline double rescale_problem::log_integrand_grad
  (double const *point, double * __restrict__ gr,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  double const out{inner_problem.log_integrand_grad(u, gr, mem)};

  // compute gr <- Sigma_chol.gr
  {
    int const m = 1, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_L{'L'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_L, &c_U, &c_N, &c_N, &n, &m, &alpha, Sigma_chol.memptr(), &n,
       gr, &n);
  }

  return out + log_ratio(point, 1, gr);
}

inline void rescale_problem::log_integrand_hess
  (double const *point, double * __restrict__ hess,
   simple_mem_stack<double>&mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.log_integrand_hess(u, hess, mem);

  // compute hess <- Sigma_chol.hess.Sigma_chol^T
  {
    int const m = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'}, c_T{'T'}, c_L{'L'};
    quadLik::detail::triangular_multiply
      (&c_L, &c_U, &c_N, &c_N, &m, &m, &alpha, Sigma_chol.memptr(), &m,
       hess, &m);
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_T, &c_N, &m, &m, &alpha, Sigma_chol.memptr(), &m,
       hess, &m);
  }
  for(size_t i = 0; i < correction.n_elem; ++i) hess[i] += correction[i];
}

inline void rescale_problem::post_process(double *res, simple_mem_stack<double> &mem) const {
  if(d) {
    if(score_map.is_empty()) detail::covariance_gradient(res + 1+p, res[0], Sigma_chol);
    return;
  }
  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.post_process(res, mem);
}

template<bool comp_grad>
rescale_shift_problem<comp_grad>::rescale_shift_problem
  (arma::mat const &Sigma, arma::vec const &m, integrand const &inner_problem):
  m{m}, Sigma_chol{arma::chol(Sigma)}, inner_problem{inner_problem} {
    if(n_out_inner < 1)
      throw std::invalid_argument("n_out_inner < 1");
    if(inner_problem.n_vars() != n_vars())
      throw std::invalid_argument("inner_problem.n_vars() != n_vars()");
    if(m.n_elem != Sigma_chol.n_rows)
      throw std::invalid_argument("m.n_elem != Sigma_chol.n_rows");
  }

template<bool comp_grad>
template<bool Save>
inline void rescale_shift_problem<comp_grad>::eval_impl
  (double const *points, size_t const n_points, double * __restrict__ outs,
   simple_mem_stack<double> &mem, double *saved, size_t stride) const {
  simple_mem_stack<double>::scope scratch(mem);
  double * const __restrict__ us{mem.get(n_points * n_vars())};


  // do the matrix product points.chol(Sigma)
  std::copy(points, points + n_points * n_vars(), us);
  {
    int const m = n_points, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, Sigma_chol.memptr(), &n,
       us, &m);
  }

  for(size_t j = 0; j < n_vars(); ++j)
    for(size_t i = 0; i < n_points; ++i)
      us[i + j * n_points] += m[j];

  simple_mem_stack<double>::scope callback_memory(mem);
  if constexpr(Save)
    inner_problem.eval_with_points(us, n_points, outs, mem, saved, stride);
  else
    inner_problem.eval(us, n_points, outs, mem);

  if constexpr(comp_grad){
    // compute the weighted points
    double const * const integrands{outs};
    outs += n_points * n_out_inner;
    for(size_t j = 0; j < n_vars(); ++j)
      for(size_t i = 0; i < n_points; ++i)
        outs[i + j * n_points] = integrands[i] *  points[i + j * n_points];

    detail::weighted_moments(points, n_points, n_vars(), integrands, outs + n_points*n_vars());
  }
}

template<bool comp_grad>
double * rescale_shift_problem<comp_grad>::rescale_center
  (double const *point, simple_mem_stack<double> &mem) const {
  double * const __restrict__ u{mem.get(n_vars())};

  std::copy(point, point + n_vars(), u);
  {
    int const m = 1, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_N, &c_N, &m, &n, &alpha, Sigma_chol.memptr(), &n,
       u, &m);
  }

  for(size_t i = 0; i < n_vars(); ++i)
    u[i] += m[i];

  return u;
}

template<bool comp_grad>
double rescale_shift_problem<comp_grad>::log_integrand
  (double const *point, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale_center(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  return inner_problem.log_integrand(u, mem);
}

template<bool comp_grad>
double rescale_shift_problem<comp_grad>::log_integrand_grad
  (double const *point, double * __restrict__ gr,
   simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale_center(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  double const out{inner_problem.log_integrand_grad(u, gr, mem)};

  // compute gr <- Sigma_chol.gr
  {
    int const m = 1, n = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_L{'L'}, c_U{'U'}, c_N{'N'};
    quadLik::detail::triangular_multiply
      (&c_L, &c_U, &c_N, &c_N, &n, &m, &alpha, Sigma_chol.memptr(), &n,
       gr, &n);
  }

  return out;
}

template<bool comp_grad>
void rescale_shift_problem<comp_grad>::log_integrand_hess
  (double const *point, double * __restrict__ hess,
   simple_mem_stack<double>&mem) const {
  simple_mem_stack<double>::scope scratch(mem);
  auto u = rescale_center(point, mem);

  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.log_integrand_hess(u, hess, mem);

  // compute hess <- Sigma_chol.hess.Sigma_chol^T
  {
    int const m = n_vars();
    constexpr double const alpha{1};
    constexpr char const c_R{'R'}, c_U{'U'}, c_N{'N'}, c_T{'T'}, c_L{'L'};
    quadLik::detail::triangular_multiply
      (&c_L, &c_U, &c_N, &c_N, &m, &m, &alpha, Sigma_chol.memptr(), &m,
       hess, &m);
    quadLik::detail::triangular_multiply
      (&c_R, &c_U, &c_T, &c_N, &m, &m, &alpha, Sigma_chol.memptr(), &m,
       hess, &m);
  }
}

template<bool comp_grad>
void rescale_shift_problem<comp_grad>::post_process
  (double *res, simple_mem_stack<double> &mem) const {
  simple_mem_stack<double>::scope callback_memory(mem);
  inner_problem.post_process(res, mem);
  if constexpr(!comp_grad)
    return;

  double const integral{res[0]};
  res += inner_problem.n_out();

  {
    arma::vec rhs(res, n_vars()), lhs(res, n_vars(), false);
    lhs = arma::solve(arma::trimatu(Sigma_chol), rhs);
  }

  res += n_vars();

  detail::covariance_gradient(res, integral, Sigma_chol);
}

} // namespace quadLik::gaussian

#endif
