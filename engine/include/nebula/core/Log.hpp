#pragma once

#include <format>
#include <string_view>
#include <utility>

// Deliberately tiny. If we outgrow it (files, filtering, threads), spdlog can replace
// write() without touching any call site.
namespace nebula::log {

enum class Level { Info, Warning, Error };

void write(Level level, std::string_view message);

template <class... Args>
void info(std::format_string<Args...> format, Args&&... args) {
    write(Level::Info, std::format(format, std::forward<Args>(args)...));
}

template <class... Args>
void warn(std::format_string<Args...> format, Args&&... args) {
    write(Level::Warning, std::format(format, std::forward<Args>(args)...));
}

template <class... Args>
void error(std::format_string<Args...> format, Args&&... args) {
    write(Level::Error, std::format(format, std::forward<Args>(args)...));
}

} // namespace nebula::log
