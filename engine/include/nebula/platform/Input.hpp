#pragma once

#include <array>
#include <cstddef>

namespace nebula {

// Engine-level key names, independent of SDL. Add keys when something needs them.
enum class Key : std::size_t { Escape, Space, N, R, Up, Down, Count };

class Input {
public:
    [[nodiscard]] bool isDown(Key key) const { return down_[index(key)]; }
    // True only during the frame in which the key went down.
    [[nodiscard]] bool wasPressed(Key key) const { return pressed_[index(key)]; }

    // Written by the platform layer.
    void beginFrame() { pressed_.fill(false); }
    void setKey(Key key, bool down) {
        if (down && !down_[index(key)]) pressed_[index(key)] = true;
        down_[index(key)] = down;
    }
    void releaseAll() { down_.fill(false); }

private:
    static constexpr std::size_t index(Key key) { return static_cast<std::size_t>(key); }
    // Not index(Key::Count): a member function cannot be used before the class is complete.
    static constexpr auto kKeyCount = static_cast<std::size_t>(Key::Count);
    std::array<bool, kKeyCount> down_{};
    std::array<bool, kKeyCount> pressed_{};
};

} // namespace nebula
