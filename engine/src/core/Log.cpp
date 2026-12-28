#include "nebula/core/Log.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <deque>
#include <iostream>
#include <mutex>

namespace nebula::log {
namespace {

constexpr std::size_t kMaxHistory = 512;

struct State {
    std::mutex mutex;
    std::deque<Entry> entries;
    Level minLevel = Level::Debug;
    // Monotonic for the life of the process, even across clearHistory(), so
    // the editor console can tell "new entries" apart from "history cleared".
    std::uint64_t nextSequence = 1;
};

// Local wall clock "HH:MM:SS" for the editor console. Computed outside the
// mutex; localtime_r/localtime_s are the thread-safe variants (the plain
// std::localtime shares a static buffer and the validation callback may log
// from a driver thread).
std::string timestampNow() {
    const std::time_t now =
        std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char buffer[16];
    std::snprintf(buffer, sizeof(buffer), "%02d:%02d:%02d", local.tm_hour, local.tm_min,
                  local.tm_sec);
    return buffer;
}

State& state() {
    static State instance;
    return instance;
}

const char* tag(Level level) {
    switch (level) {
    case Level::Debug: return "[debug] ";
    case Level::Info: return "[info ] ";
    case Level::Warning: return "[warn ] ";
    case Level::Error: return "[error] ";
    }
    return "[info ] ";
}

} // namespace

void write(Level level, std::string_view message) {
    State& s = state();
    std::string timestamp = timestampNow();
    {
        std::lock_guard lock{s.mutex};
        if (static_cast<int>(level) < static_cast<int>(s.minLevel)) return;
        s.entries.push_back(
            {level, std::string{message}, std::move(timestamp), s.nextSequence++});
        while (s.entries.size() > kMaxHistory) s.entries.pop_front();
    }
    // cerr is unbuffered: nothing is lost on a crash. The validation callback
    // can call this from a driver thread, hence the mutex above.
    std::cerr << tag(level) << message << '\n';
}

std::vector<Entry> history() {
    State& s = state();
    std::lock_guard lock{s.mutex};
    return {s.entries.begin(), s.entries.end()};
}

void clearHistory() {
    State& s = state();
    std::lock_guard lock{s.mutex};
    s.entries.clear();
}

void setMinLevel(Level level) {
    State& s = state();
    std::lock_guard lock{s.mutex};
    s.minLevel = level;
}

std::size_t countAtLeast(Level level) {
    State& s = state();
    std::lock_guard lock{s.mutex};
    std::size_t count = 0;
    for (const Entry& entry : s.entries)
        if (static_cast<int>(entry.level) >= static_cast<int>(level)) ++count;
    return count;
}

} // namespace nebula::log
