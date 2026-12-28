#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <string_view>

namespace nebula {

// Counts of messages reported by the Vulkan validation layer, by
// severity. The debug-utils callback increments these from whichever
// thread triggered the message (including shutdown), so they are
// atomic and the struct must outlive the renderer -- declare it
// outside the scope that owns the renderer, as sandbox/editor do.
struct ValidationMessageCounts {
    std::atomic<std::uint32_t> errors{0};
    std::atomic<std::uint32_t> warnings{0};
};

// Parse a validation toggle value ("1"/"true"/"on"/"yes" -> true,
// "0"/"false"/"off"/"no" -> false, case-insensitive, surrounding
// whitespace ignored). Anything else is nullopt: the caller decides
// whether that is a usage error (CLI) or a warning (environment).
[[nodiscard]] std::optional<bool> parseValidationToggle(std::string_view value);

// Decide whether validation runs. Precedence, highest first:
//   1. an explicit command-line choice (--validation/--no-validation)
//   2. the NEBULA_VALIDATION environment variable, when set and valid
//   3. the build default (on in Debug, off in Release; RendererConfig)
// Pure and GPU-free so the precedence is unit-tested.
[[nodiscard]] bool resolveValidation(std::optional<bool> commandLine,
                                     std::optional<bool> environment, bool buildDefault);

// The NEBULA_VALIDATION environment toggle, or nullopt when unset or
// unparseable. An unparseable value is logged as a warning and treated
// as unset -- a typo in an env var should not stop the engine starting.
[[nodiscard]] std::optional<bool> validationFromEnvironment();

} // namespace nebula
