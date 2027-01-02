// SPDX-License-Identifier: Apache-2.0
#ifndef QUADLIK_DETAIL_TERM_INPUT_H
#define QUADLIK_DETAIL_TERM_INPUT_H

#include <functional>
#include <memory>
#include <variant>

namespace quadLik::detail {

// Copy even an rvalue Armadillo object. Moving a view can retain its external
// buffer. Only an explicit reference wrapper selects the non-owning case.
template<class T>
class term_input {
  std::variant<T, T const *> data;

public:
  explicit term_input(T const &value): data(std::in_place_index<0>, value) {}

  template<class U>
  explicit term_input(std::reference_wrapper<U> value):
    data(std::in_place_index<1>, std::addressof(value.get())) {}

  T const &get() const {
    if(auto ref = std::get_if<1>(&data)) return **ref;
    return std::get<0>(data);
  }
};

} // namespace quadLik::detail

#endif
