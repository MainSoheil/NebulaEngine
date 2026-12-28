#include "nebula/renderer/Validation.hpp"

#include "nebula/core/Log.hpp"

#include <array>
#include <cctype>
#include <cstdlib>
#include <string>

namespace nebula {

std::optional<bool> parseValidationToggle(std::string_view value) {
    std::string normalized;
    normalized.reserve(value.size());
    for (const char c : value) {
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        normalized.push_back(
            static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    constexpr std::array<std::string_view, 4> kTrue{"1", "true", "on", "yes"};
    constexpr std::array<std::string_view, 4> kFalse{"0", "false", "off", "no"};
    for (const auto candidate : kTrue) {
        if (normalized == candidate) return true;
    }
    for (const auto candidate : kFalse) {
        if (normalized == candidate) return false;
    }
    return std::nullopt;
}

bool resolveValidation(std::optional<bool> commandLine, std::optional<bool> environment,
                       bool buildDefault) {
    if (commandLine) return *commandLine;
    if (environment) return *environment;
    return buildDefault;
}

std::optional<bool> validationFromEnvironment() {
    const char* value = std::getenv("NEBULA_VALIDATION");
    if (!value) return std::nullopt;
    const auto parsed = parseValidationToggle(value);
    if (!parsed) {
        log::warn("NEBULA_VALIDATION='{}' is not a recognised toggle "
                  "(use 1/0, true/false, on/off); ignoring it",
                  value);
    }
    return parsed;
}

} // namespace nebula
