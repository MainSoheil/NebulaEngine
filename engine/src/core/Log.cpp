#include "nebula/core/Log.hpp"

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
};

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
    {
        std::lock_guard lock{s.mutex};
        if (static_cast<int>(level) < static_cast<int>(s.minLevel)) return;
        s.entries.push_back({level, std::string{message}});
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
