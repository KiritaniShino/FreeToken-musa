#pragma once

// std::source_location is unavailable in the MUSA clang: libstdc++ gates the
// type on __has_builtin(__builtin_source_location), which is false there. Fall
// back to a constant location so host diagnostics still compile; compilers with
// the real builtin (CUDA nvcc/clang, GCC) keep std::source_location.
#if defined(__has_builtin)
#if __has_builtin(__builtin_source_location)
#define FREETOKEN_HAS_STD_SOURCE_LOCATION 1
#endif
#endif

#ifdef FREETOKEN_HAS_STD_SOURCE_LOCATION
#include <source_location>
#else
namespace std {
struct source_location {
  static constexpr source_location current() noexcept { return source_location{}; }
  constexpr const char* file_name() const noexcept { return "<unknown>"; }
  constexpr const char* function_name() const noexcept { return "<unknown>"; }
  constexpr unsigned line() const noexcept { return 0; }
  constexpr unsigned column() const noexcept { return 0; }
};
}  // namespace std
#endif
