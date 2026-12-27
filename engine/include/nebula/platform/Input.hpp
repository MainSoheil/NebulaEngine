#pragma once

#include <array>
#include <cstddef>

namespace nebula {

// Engine-level key names, independent of SDL. Physical positions (scancodes),
// so controls survive non-US layouts. Add keys when something needs them.
enum class Key : std::size_t {
    Escape, Space, Tab, Enter, Delete, Backspace,
    W, A, S, D, Q, E, F, G, H, N, P, R, X, Y, Z, C, V,
    Up, Down, Left, Right,
    Num1, Num2, Num3, Num4,
    Shift, Control, Alt,
    F1, F2,
    Count
};

enum class MouseButton : std::size_t { Left, Middle, Right, Count };

// Snapshot of keyboard and mouse for one frame. The platform layer writes it;
// experiments and the editor only read it.
class Input {
public:
    [[nodiscard]] bool isDown(Key key) const { return down_[index(key)]; }
    // True only during the frame in which the key went down.
    [[nodiscard]] bool wasPressed(Key key) const { return pressed_[index(key)]; }

    [[nodiscard]] bool mouseDown(MouseButton button) const { return mouseDown_[index(button)]; }
    [[nodiscard]] bool mousePressed(MouseButton button) const { return mousePressed_[index(button)]; }
    // Window coordinates in pixels, origin top-left.
    [[nodiscard]] float mouseX() const { return mouseX_; }
    [[nodiscard]] float mouseY() const { return mouseY_; }
    // Movement since last frame, and wheel steps this frame.
    [[nodiscard]] float mouseDeltaX() const { return deltaX_; }
    [[nodiscard]] float mouseDeltaY() const { return deltaY_; }
    [[nodiscard]] float wheelDelta() const { return wheel_; }

    // Written by the platform layer.
    void beginFrame() {
        pressed_.fill(false);
        mousePressed_.fill(false);
        deltaX_ = deltaY_ = wheel_ = 0.0f;
    }
    void setKey(Key key, bool down) {
        if (down && !down_[index(key)]) pressed_[index(key)] = true;
        down_[index(key)] = down;
    }
    void setMouseButton(MouseButton button, bool down) {
        if (down && !mouseDown_[index(button)]) mousePressed_[index(button)] = true;
        mouseDown_[index(button)] = down;
    }
    void setMousePosition(float x, float y) {
        mouseX_ = x;
        mouseY_ = y;
    }
    void addMouseDelta(float dx, float dy) {
        deltaX_ += dx;
        deltaY_ += dy;
    }
    void addWheel(float steps) { wheel_ += steps; }
    void releaseAll() {
        down_.fill(false);
        mouseDown_.fill(false);
    }

private:
    static constexpr std::size_t index(Key key) { return static_cast<std::size_t>(key); }
    static constexpr std::size_t index(MouseButton button) {
        return static_cast<std::size_t>(button);
    }
    static constexpr auto kKeyCount = static_cast<std::size_t>(Key::Count);
    static constexpr auto kButtonCount = static_cast<std::size_t>(MouseButton::Count);
    std::array<bool, kKeyCount> down_{};
    std::array<bool, kKeyCount> pressed_{};
    std::array<bool, kButtonCount> mouseDown_{};
    std::array<bool, kButtonCount> mousePressed_{};
    float mouseX_ = 0.0f;
    float mouseY_ = 0.0f;
    float deltaX_ = 0.0f;
    float deltaY_ = 0.0f;
    float wheel_ = 0.0f;
};

} // namespace nebula
