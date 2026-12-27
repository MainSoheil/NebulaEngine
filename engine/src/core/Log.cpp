#include "nebula/core/Log.hpp"

#include <iostream>

namespace nebula::log {

void write(Level level, std::string_view message) {
    const char* tag = level == Level::Info      ? "[info ] "
                      : level == Level::Warning ? "[warn ] "
                                                : "[error] ";
    std::cerr << tag << message << '\n'; // cerr is unbuffered: nothing is lost on a crash
}

} // namespace nebula::log
