// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_GAUSSIAN_HERMITE_H
#define QUADLIK_GAUSSIAN_HERMITE_H

#include "hermite-rule.h"
#include "../detail/accumulate-batch.h"

namespace quadLik::gaussian {
namespace detail {

// Recursive functions for tensor quadrature.
inline void ghq_fill_fixed
  (size_t const lvl, double * const points, double * const weights,
   size_t const n_points, hermite_rule_view const &dat){
  // how many times should we repeat each node?
  size_t const n_nodes{dat.n_nodes};
  size_t n_rep{1};
  for(size_t i = 1; i < lvl; ++i)
    n_rep *= n_nodes;

  // fill the weights and points
  double *p{points}, *w{weights};
  for(size_t j = 0; j < n_points;)
      for(size_t n = 0; n < n_nodes; ++n)
        for(size_t i = 0; i < n_rep; ++i, ++j){
          *p++  = dat.nodes[n];
          *w++ *= dat.weights[n];
        }

  if(lvl > 1)
    ghq_fill_fixed(lvl - 1, points + n_points, weights, n_points, dat);
}

template<class Batch>
inline void ghq_inner(size_t lvl, size_t idx_fix, size_t n_points, size_t n_vars,
                      double *points, double const *weights, hermite_rule_view const &dat,
                      simple_mem_stack<double> &mem, Batch &batch) {
  if(lvl == idx_fix) {
    batch(points, weights, n_points);
    return;
  }

  // we have to go through all the configurations recursively
  simple_mem_stack<double>::scope level_memory(mem);
  double * const __restrict__ weights_scaled{mem.get(n_points)};

  size_t const n_nodes{dat.n_nodes};
  for(size_t j  = 0; j < n_nodes; ++j){
    double * const p{points + (n_vars - lvl) * n_points};
    for(size_t i = 0; i < n_points; ++i){
      weights_scaled[i] = dat.weights[j] * weights[i];
      p[i] = dat.nodes[j];
    }

    // run the next level
    ghq_inner(lvl - 1, idx_fix, n_points, n_vars, points, weights_scaled,
              dat, mem, batch);
  }
}

template<class Batch>
inline void visit_tensor_batches(hermite_rule_view const &ghq_data_in, size_t n_vars, size_t n_out,
                                 simple_mem_stack<double> &mem, size_t target_size, Batch batch) {
  size_t const n_nodes = ghq_data_in.n_nodes;

  // determine the maximum number of points we will use and the "fixed" level
  size_t idx_fix{1};
  size_t n_points{n_nodes};
  for(; n_points * n_nodes < target_size && idx_fix < n_vars; ++idx_fix)
    n_points *= n_nodes;

  simple_mem_stack<double>::scope batch_memory(mem);
  // get the memory we need
  double * const points
    {mem.get(n_points * (1 + n_vars + n_out))},
         * const outs{points + n_points * n_vars},
         * const weights{outs + n_points * n_out};

  // The prepared rule already integrates against the standard normal density.
  std::fill(weights, weights + n_points, 1);

  // the points matrix has a "fixed part" that never changes and set the
  // corresponding weights
  detail::ghq_fill_fixed
    (idx_fix, points + n_points * (n_vars - idx_fix), weights, n_points,
     ghq_data_in);

  auto visit = [&](double const *x, double const *w, size_t n) {
    batch(x, w, n, outs);
  };
  ghq_inner(n_vars, idx_fix, n_points, n_vars, points, weights, ghq_data_in, mem, visit);
}

// Include at least one full axis. As before, only include another axis
// if the resulting number of rows is strictly below the target size.
template<class Writer = std::nullptr_t>
inline void integrate_rule(likelihood_detail::rule_output res, hermite_rule_view const &rule,
                           integrand const &problem, simple_mem_stack<double> &mem,
                           size_t target_size = default_batch_size, Writer writer = nullptr) {
  auto const n_out = problem.n_out();
  if(n_out == 0) return;
  auto const n_vars = problem.n_vars();
  if(rule.n_nodes == 0 || n_vars == 0)
    throw std::invalid_argument("Supply at least one node and one variable");
  quadLik::detail::batch_accumulator sum(res, problem);
  detail::visit_tensor_batches(rule, n_vars, n_out, mem, target_size,
    [&](double const *points, double const *weights, size_t n, double *outs) {
      sum.add(outs, n, points, weights, mem, writer);
    });
  sum.finish(mem);
}

} // namespace detail

inline void integrate_rule(likelihood_detail::rule_output out, prepared_hermite const &rule,
                           integrand const &problem, simple_mem_stack<double> &mem,
                           std::size_t target_size = default_batch_size) {
  detail::integrate_rule(out, {rule.nodes, rule.weights, rule.n_nodes},
                         problem, mem, target_size);
}

/// Use this many Gauss-Hermite nodes in each dimension.
struct hermite {
  int order;
};

inline size_t rule_point_count(hermite rule, size_t dimension) {
  if(rule.order < 1 || !dimension || dimension > 512)
    throw std::invalid_argument("Supply a positive Hermite order and 1 to 512 variables");
  size_t const order = rule.order;
  size_t count = 1;
  for(size_t j = 0; j < dimension; ++j) {
    if(count > std::numeric_limits<size_t>::max() / order)
      throw std::length_error("Too many Hermite points");
    count *= order;
  }
  return count;
}

inline size_t rule_point_count(prepared_hermite const &rule, size_t dimension) {
  return rule_point_count(hermite{static_cast<int>(rule.n_nodes)}, dimension);
}

inline void integrate_rule(likelihood_detail::rule_output out, prepared_hermite const &rule,
                           integrand const &problem, simple_mem_stack<double> &mem,
                           contribution_writer &writer, size_t target_size = default_batch_size) {
  if(!target_size || target_size > std::numeric_limits<int>::max() ||
     problem.n_out() > std::numeric_limits<int>::max())
    throw std::invalid_argument("Invalid Hermite batch size or output count");
  size_t const max_rows = std::max(rule.n_nodes, target_size);
  if(max_rows > std::numeric_limits<size_t>::max() / rule.n_nodes ||
     max_rows > std::vector<double>().max_size() / (1 + problem.n_vars() + problem.n_out()))
    throw std::length_error("Hermite batch exceeds supported dimensions");
  detail::integrate_rule(out, {rule.nodes, rule.weights, rule.n_nodes},
                         problem, mem, target_size, &writer);
}

inline void integrate_rule(likelihood_detail::rule_output out, hermite rule,
                           integrand const &problem, simple_mem_stack<double> &mem,
                           std::size_t target_size = default_batch_size) {
  integrate_rule(out, hermite_rule(rule.order), problem, mem, target_size);
}

inline void integrate_rule(likelihood_detail::rule_output out, hermite rule,
                           integrand const &problem, simple_mem_stack<double> &mem,
                           contribution_writer &writer, size_t target_size = default_batch_size) {
  integrate_rule(out, hermite_rule(rule.order), problem, mem, writer, target_size);
}

} // namespace quadLik::gaussian

namespace quadLik::likelihood_detail {
template<> inline constexpr bool returns_log_scale<gaussian::hermite> = true;
template<> inline constexpr bool returns_log_scale<gaussian::prepared_hermite> = true;
}

#endif
