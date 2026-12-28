#pragma once

#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// One logging entry point for the whole engine. Messages go to stderr and into
// a bounded in-memory history, which is what the editor console displays.
// Call sites never change if a bigger logger replaces write() later.
namespace nebula::log {

enum class Level { Debug, Info, Warning, Error };

struct Entry {
    Level level;
    std::string message;
    std::string timestamp; // local wall clock "HH:MM:SS", for the editor console
    std::uint64_t sequence = 0; // monotonic; lets the console append incrementally
};

void write(Level level, std::string_view message);

// Console support: the most recent entries, oldest first.
[[nodiscard]] std::vector<Entry> history();
void clearHistory();
void setMinLevel(Level level); // messages below this are dropped entirely
[[nodiscard]] std::size_t countAtLeast(Level level);

template <class... Args>
void debug(std::format_string<Args...> format, Args&&... args) {
    write(Level::Debug, std::format(format, std::forward<Args>(args)...));
}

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
