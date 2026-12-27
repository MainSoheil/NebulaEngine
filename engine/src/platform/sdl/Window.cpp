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
    case SDL_SCANCODE_N: return Key::N;
    case SDL_SCANCODE_R: return Key::R;
    case SDL_SCANCODE_UP: return Key::Up;
    case SDL_SCANCODE_DOWN: return Key::Down;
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
    log::info("SDL headers {}, SDL3.dll {}", versionString(compiled), versionString(linked));
    if (linked < compiled) log::warn("SDL3.dll is older than the headers used to build");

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
        switch (event.type) {
        case SDL_EVENT_QUIT:
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            shouldClose_ = true;
            break;
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
            if (const auto key = toKey(event.key.scancode)) input.setKey(*key, event.key.down);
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

void Window::setTitle(const std::string& title) {
    SDL_SetWindowTitle(window_, title.c_str());
}

} // namespace nebula
