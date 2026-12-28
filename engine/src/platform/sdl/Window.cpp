#include "nebula/platform/Window.hpp"

#include "nebula/core/Log.hpp"
#include "nebula/platform/Input.hpp"

#include <SDL3/SDL.h>
// We keep a normal main() in the sandbox, so SDL must not rename or replace it.
#define SDL_MAIN_HANDLED
#include <SDL3/SDL_main.h>

#include <optional>
#include <stdexcept>
#include <string>

namespace nebula {
namespace {

std::optional<Key> toKey(SDL_Scancode code) {
    // Scancodes are physical key positions, so controls survive non-US layouts
    // (including a Persian one).
    switch (code) {
    case SDL_SCANCODE_ESCAPE: return Key::Escape;
    case SDL_SCANCODE_SPACE: return Key::Space;
    case SDL_SCANCODE_TAB: return Key::Tab;
    case SDL_SCANCODE_RETURN: return Key::Enter;
    case SDL_SCANCODE_DELETE: return Key::Delete;
    case SDL_SCANCODE_BACKSPACE: return Key::Backspace;
    case SDL_SCANCODE_W: return Key::W;
    case SDL_SCANCODE_A: return Key::A;
    case SDL_SCANCODE_S: return Key::S;
    case SDL_SCANCODE_D: return Key::D;
    case SDL_SCANCODE_Q: return Key::Q;
    case SDL_SCANCODE_E: return Key::E;
    case SDL_SCANCODE_F: return Key::F;
    case SDL_SCANCODE_G: return Key::G;
    case SDL_SCANCODE_H: return Key::H;
    case SDL_SCANCODE_N: return Key::N;
    case SDL_SCANCODE_P: return Key::P;
    case SDL_SCANCODE_R: return Key::R;
    case SDL_SCANCODE_X: return Key::X;
    case SDL_SCANCODE_Y: return Key::Y;
    case SDL_SCANCODE_Z: return Key::Z;
    case SDL_SCANCODE_C: return Key::C;
    case SDL_SCANCODE_V: return Key::V;
    case SDL_SCANCODE_UP: return Key::Up;
    case SDL_SCANCODE_DOWN: return Key::Down;
    case SDL_SCANCODE_LEFT: return Key::Left;
    case SDL_SCANCODE_RIGHT: return Key::Right;
    case SDL_SCANCODE_1: return Key::Num1;
    case SDL_SCANCODE_2: return Key::Num2;
    case SDL_SCANCODE_3: return Key::Num3;
    case SDL_SCANCODE_4: return Key::Num4;
    case SDL_SCANCODE_LSHIFT:
    case SDL_SCANCODE_RSHIFT: return Key::Shift;
    case SDL_SCANCODE_LCTRL:
    case SDL_SCANCODE_RCTRL: return Key::Control;
    case SDL_SCANCODE_LALT:
    case SDL_SCANCODE_RALT: return Key::Alt;
    case SDL_SCANCODE_F1: return Key::F1;
    case SDL_SCANCODE_F2: return Key::F2;
    default: return std::nullopt;
    }
}

std::optional<MouseButton> toButton(Uint8 button) {
    switch (button) {
    case SDL_BUTTON_LEFT: return MouseButton::Left;
    case SDL_BUTTON_MIDDLE: return MouseButton::Middle;
    case SDL_BUTTON_RIGHT: return MouseButton::Right;
    default: return std::nullopt;
    }
}

std::string versionString(int v) {
    return std::format("{}.{}.{}", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v),
                       SDL_VERSIONNUM_MICRO(v));
}

[[noreturn]] void fail(const char* what) {
    const std::string message = std::format("{}: {}", what, SDL_GetError());
    SDL_Quit();
    throw std::runtime_error(message);
}

} // namespace

Window::Window(const WindowConfig& config) {
    // Headers and DLL come from different files; say so loudly if they disagree.
    const int compiled = SDL_VERSION;
    const int linked = SDL_GetVersion();
    log::info("SDL headers {}, SDL3 library {}", versionString(compiled), versionString(linked));
    if (linked < compiled) log::warn("SDL3 library is older than the headers used to build");

    SDL_SetMainReady();
    if (!SDL_Init(SDL_INIT_VIDEO)) fail("SDL_Init failed");

    window_ = SDL_CreateWindow(config.title.c_str(), config.width, config.height,
                               SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE |
                                   SDL_WINDOW_HIGH_PIXEL_DENSITY);
    // A constructor that throws never runs its destructor, so fail() cleans up itself.
    if (!window_) fail("SDL_CreateWindow failed");
}

Window::~Window() {
    SDL_DestroyWindow(window_);
    SDL_Quit();
}

void Window::pollEvents(Input& input) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        // The editor's ImGui backend sees every raw event, before our own
        // translation; it decides for itself what it captures.
        if (eventCallback_) eventCallback_(&event);
        switch (event.type) {
        case SDL_EVENT_QUIT:
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            shouldClose_ = true;
            break;
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
            if (const auto key = toKey(event.key.scancode)) input.setKey(*key, event.key.down);
            break;
        case SDL_EVENT_MOUSE_MOTION:
            input.setMousePosition(event.motion.x, event.motion.y);
            input.addMouseDelta(event.motion.xrel, event.motion.yrel);
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (const auto button = toButton(event.button.button))
                input.setMouseButton(*button, event.button.down);
            input.setMousePosition(event.button.x, event.button.y);
            break;
        case SDL_EVENT_MOUSE_WHEEL:
            input.addWheel(event.wheel.y);
            break;
        case SDL_EVENT_WINDOW_FOCUS_LOST:
            input.releaseAll(); // otherwise keys stay "held" after alt-tab
            break;
        default:
            break;
        }
    }
}

void Window::waitForEvent() {
    SDL_WaitEventTimeout(nullptr, 100);
}

bool Window::minimized() const {
    return (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) != 0;
}

Extent Window::pixelSize() const {
    int width = 0;
    int height = 0;
    SDL_GetWindowSizeInPixels(window_, &width, &height);
    return {static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
}

Extent Window::windowSize() const {
    int width = 0;
    int height = 0;
    SDL_GetWindowSize(window_, &width, &height);
    return {static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
}

float Window::displayScale() const {
    const float scale = SDL_GetWindowDisplayScale(window_);
    if (scale > 0.0f) return scale;
    // Fallback: pixels per window unit. Either axis works; use the larger
    // extent so a zero height cannot hide a real scale.
    const Extent pixels = pixelSize();
    const Extent units = windowSize();
    if (units.width > 0 && pixels.width > 0)
        return static_cast<float>(pixels.width) / static_cast<float>(units.width);
    if (units.height > 0 && pixels.height > 0)
        return static_cast<float>(pixels.height) / static_cast<float>(units.height);
    return 1.0f;
}

void Window::setRelativeMouse(bool enabled) {
    SDL_SetWindowRelativeMouseMode(window_, enabled);
}

void Window::setTitle(const std::string& title) {
    SDL_SetWindowTitle(window_, title.c_str());
}

} // namespace nebula
