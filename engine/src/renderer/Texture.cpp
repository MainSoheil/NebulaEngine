#include "nebula/renderer/Texture.hpp"

#include "nebula/core/Log.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <utility>

// stb_image is vendored (public domain / MIT, see the header's license text)
// because writing a correct PNG+JPEG decoder is a project of its own and
// Nebula's learning budget belongs to Vulkan. It is included in exactly one
// translation unit, with its warnings silenced locally, and nothing outside
// this file knows it exists. ADR 0004 records the decision.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wconversion"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#define STBI_ONLY_GIF
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace nebula {
namespace {

std::uint64_t nextTextureId() {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1);
}

std::uint8_t toByte(float value) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
}

void setPixel(TextureData& texture, std::uint32_t x, std::uint32_t y, glm::vec4 color) {
    const std::size_t offset = (static_cast<std::size_t>(y) * texture.width + x) * 4;
    texture.pixels[offset + 0] = toByte(color.r);
    texture.pixels[offset + 1] = toByte(color.g);
    texture.pixels[offset + 2] = toByte(color.b);
    texture.pixels[offset + 3] = toByte(color.a);
}

TexturePtr blank(std::string name, std::uint32_t size, TextureColorSpace colorSpace,
                 std::string source) {
    if (size == 0 || size > 8192)
        throw std::invalid_argument("procedural texture size must be in [1, 8192]");
    auto texture = std::make_shared<TextureData>(std::move(name));
    texture->width = size;
    texture->height = size;
    texture->pixels.assign(static_cast<std::size_t>(size) * size * 4, 255);
    texture->colorSpace = colorSpace;
    texture->source = std::move(source);
    return texture;
}

std::string colorText(glm::vec4 c) {
    return std::format("{:.4g},{:.4g},{:.4g},{:.4g}", c.r, c.g, c.b, c.a);
}

// Deterministic tileable value noise: hash lattice points with wraparound so
// the texture tiles seamlessly under Repeat wrapping.
float latticeHash(int x, int y, int period, std::uint32_t seed) {
    x = ((x % period) + period) % period;
    y = ((y % period) + period) % period;
    std::uint32_t h = seed + static_cast<std::uint32_t>(x) * 374761393u +
                      static_cast<std::uint32_t>(y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return static_cast<float>((h ^ (h >> 16)) & 0xffffffu) / static_cast<float>(0xffffffu);
}

float valueNoise(float u, float v, int period, std::uint32_t seed) {
    const float x = u * static_cast<float>(period);
    const float y = v * static_cast<float>(period);
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    const float sx = fx * fx * (3.0f - 2.0f * fx);
    const float sy = fy * fy * (3.0f - 2.0f * fy);
    const float a = latticeHash(x0, y0, period, seed);
    const float b = latticeHash(x0 + 1, y0, period, seed);
    const float c = latticeHash(x0, y0 + 1, period, seed);
    const float d = latticeHash(x0 + 1, y0 + 1, period, seed);
    return std::lerp(std::lerp(a, b, sx), std::lerp(c, d, sx), sy);
}

std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t pos = text.find(separator, start);
        parts.push_back(text.substr(start, pos == std::string::npos ? pos : pos - start));
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return parts;
}

glm::vec4 parseColor(const std::string& text) {
    const auto parts = split(text, ',');
    if (parts.size() != 4) throw std::runtime_error("bad colour in texture descriptor: " + text);
    return {std::stof(parts[0]), std::stof(parts[1]), std::stof(parts[2]), std::stof(parts[3])};
}

} // namespace

TextureData::TextureData() : id_(nextTextureId()) {}
TextureData::TextureData(std::string textureName)
    : name(std::move(textureName)), id_(nextTextureId()) {}

std::shared_ptr<TextureData> TextureData::clone() const {
    auto copy = std::make_shared<TextureData>(name); // fresh id
    copy->width = width;
    copy->height = height;
    copy->pixels = pixels;
    copy->colorSpace = colorSpace;
    copy->source = source;
    return copy;
}

void TextureData::validate() const {
    if (!valid())
        throw std::invalid_argument(std::format(
            "texture '{}' is invalid: {}x{} with {} pixel bytes (expected {})", name, width,
            height, pixels.size(), static_cast<std::size_t>(width) * height * 4));
    if (width > 16384 || height > 16384)
        throw std::invalid_argument("texture '" + name + "' exceeds 16384 texels per side");
}

namespace {

// Shared tail of loadTexture/loadTextureFromMemory: wrap stb's RGBA8 output
// (already vertically flipped by the caller) in a TextureData.
TexturePtr finishLoadedTexture(const std::string& name, const std::string& source,
                               unsigned char* data, int width, int height, int channels,
                               TextureColorSpace colorSpace) {
    auto texture = std::make_shared<TextureData>(name);
    texture->width = static_cast<std::uint32_t>(width);
    texture->height = static_cast<std::uint32_t>(height);
    texture->pixels.assign(data, data + static_cast<std::size_t>(width) * height * 4);
    texture->colorSpace = colorSpace;
    texture->source = source;
    stbi_image_free(data);
    texture->validate();
    log::info("Texture: loaded '{}' ({}x{}, {} source channels, {})", name, width, height,
              channels, colorSpace == TextureColorSpace::Srgb ? "sRGB" : "linear");
    return texture;
}

} // namespace

TexturePtr loadTexture(const std::string& path, TextureColorSpace colorSpace) {
    // Nebula UVs have v=1 at the top; image files store the top row first.
    // Flipping on load makes file textures appear upright on primitives.
    stbi_set_flip_vertically_on_load(1);
    int width = 0;
    int height = 0;
    int channels = 0;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, 4);
    if (!data) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::format("loadTexture('{}') failed: {}", path,
                                             reason ? reason : "unknown error"));
    }
    return finishLoadedTexture(path, path, data, width, height, channels, colorSpace);
}

TexturePtr loadTextureFromMemory(const std::string& name, const std::uint8_t* data,
                                 std::size_t size, TextureColorSpace colorSpace) {
    if (!data || size == 0 ||
        size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error(
            std::format("loadTextureFromMemory('{}') failed: no image data", name));
    // Same flip as loadTexture: row 0 ends up the BOTTOM of the image, so
    // Nebula's v=1-at-the-top UVs sample it upright.
    stbi_set_flip_vertically_on_load(1);
    int width = 0;
    int height = 0;
    int channels = 0;
    unsigned char* pixels = stbi_load_from_memory(
        data, static_cast<int>(size), &width, &height, &channels, 4);
    if (!pixels) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::format("loadTextureFromMemory('{}') failed: {}", name,
                                             reason ? reason : "unknown error"));
    }
    // source stays empty: embedded pixels have no file to reload from.
    return finishLoadedTexture(name, "", pixels, width, height, channels, colorSpace);
}

TexturePtr makeSolidTexture(std::string name, glm::vec4 color, TextureColorSpace colorSpace) {
    auto texture = blank(name, 1, colorSpace,
                         std::format("procedural:solid:{}", colorText(color)));
    setPixel(*texture, 0, 0, color);
    return texture;
}

TexturePtr makeCheckerTexture(std::string name, std::uint32_t size, std::uint32_t cells,
                              glm::vec4 colorA, glm::vec4 colorB, TextureColorSpace colorSpace) {
    cells = std::max(cells, 1u);
    auto texture = blank(name, size, colorSpace,
                         std::format("procedural:checker:{}:{}:{}:{}", size, cells,
                                     colorText(colorA), colorText(colorB)));
    for (std::uint32_t y = 0; y < size; ++y)
        for (std::uint32_t x = 0; x < size; ++x) {
            const bool even = ((x * cells / size) + (y * cells / size)) % 2 == 0;
            setPixel(*texture, x, y, even ? colorA : colorB);
        }
    return texture;
}

TexturePtr makeStripesTexture(std::string name, std::uint32_t size, std::uint32_t stripes,
                              glm::vec4 colorA, glm::vec4 colorB, TextureColorSpace colorSpace) {
    stripes = std::max(stripes, 1u);
    auto texture = blank(name, size, colorSpace,
                         std::format("procedural:stripes:{}:{}:{}:{}", size, stripes,
                                     colorText(colorA), colorText(colorB)));
    for (std::uint32_t y = 0; y < size; ++y)
        for (std::uint32_t x = 0; x < size; ++x) {
            const bool even = (x * stripes / size) % 2 == 0;
            setPixel(*texture, x, y, even ? colorA : colorB);
        }
    return texture;
}

TexturePtr makeNoiseTexture(std::string name, std::uint32_t size, std::uint32_t seed, float low,
                            float high, TextureColorSpace colorSpace) {
    auto texture = blank(name, size, colorSpace,
                         std::format("procedural:noise:{}:{}:{:.4g}:{:.4g}", size, seed, low,
                                     high));
    for (std::uint32_t y = 0; y < size; ++y)
        for (std::uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(size);
            const float v = static_cast<float>(y) / static_cast<float>(size);
            float value = 0.0f;
            float amplitude = 0.5f;
            for (int octave = 0; octave < 4; ++octave) {
                value += amplitude * valueNoise(u, v, 4 << octave, seed + octave * 101u);
                amplitude *= 0.5f;
            }
            value /= 0.9375f; // sum of amplitudes
            const float grey = std::lerp(low, high, std::clamp(value, 0.0f, 1.0f));
            setPixel(*texture, x, y, {grey, grey, grey, 1.0f});
        }
    return texture;
}

TexturePtr makeBumpNormalTexture(std::string name, std::uint32_t size, float frequency,
                                 float strength) {
    auto texture = blank(name, size, TextureColorSpace::Linear,
                         std::format("procedural:bump-normal:{}:{:.4g}:{:.4g}", size, frequency,
                                     strength));
    // Height h(u,v) = sin/cos bumps; the normal is (-dh/du, -dh/dv, 1)
    // normalised, encoded into RGB. Tileable because frequency is integral
    // in practice (callers pass whole numbers for seamless tiling).
    const float twoPi = 6.28318530718f;
    for (std::uint32_t y = 0; y < size; ++y)
        for (std::uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(size);
            const float v = static_cast<float>(y) / static_cast<float>(size);
            const float dhdu = std::cos(u * twoPi * frequency) *
                               std::sin(v * twoPi * frequency) * strength;
            const float dhdv = std::sin(u * twoPi * frequency) *
                               std::cos(v * twoPi * frequency) * strength;
            const float invLength = 1.0f / std::sqrt(dhdu * dhdu + dhdv * dhdv + 1.0f);
            setPixel(*texture, x, y,
                     {(-dhdu * invLength) * 0.5f + 0.5f, (-dhdv * invLength) * 0.5f + 0.5f,
                      invLength * 0.5f + 0.5f, 1.0f});
        }
    return texture;
}

TexturePtr makeRadialTexture(std::string name, std::uint32_t size, glm::vec4 centerColor,
                             glm::vec4 edgeColor, TextureColorSpace colorSpace) {
    auto texture = blank(name, size, colorSpace,
                         std::format("procedural:radial:{}:{}:{}", size, colorText(centerColor),
                                     colorText(edgeColor)));
    for (std::uint32_t y = 0; y < size; ++y)
        for (std::uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(size) * 2.0f - 1.0f;
            const float v = static_cast<float>(y) / static_cast<float>(size) * 2.0f - 1.0f;
            const float t = std::clamp(std::sqrt(u * u + v * v), 0.0f, 1.0f);
            setPixel(*texture, x, y,
                     {std::lerp(centerColor.r, edgeColor.r, t),
                      std::lerp(centerColor.g, edgeColor.g, t),
                      std::lerp(centerColor.b, edgeColor.b, t),
                      std::lerp(centerColor.a, edgeColor.a, t)});
        }
    return texture;
}

TexturePtr resolveTextureSource(const std::string& source, TextureColorSpace colorSpace) {
    if (!source.starts_with("procedural:")) return loadTexture(source, colorSpace);
    const auto parts = split(source, ':');
    // parts[0] == "procedural", parts[1] == kind
    if (parts.size() < 2) throw std::runtime_error("bad texture descriptor: " + source);
    const std::string& kind = parts[1];
    auto need = [&](std::size_t count) {
        if (parts.size() != count)
            throw std::runtime_error("bad texture descriptor: " + source);
    };
    if (kind == "solid") {
        need(3);
        return makeSolidTexture(source, parseColor(parts[2]), colorSpace);
    }
    if (kind == "checker") {
        need(6);
        return makeCheckerTexture(source, static_cast<std::uint32_t>(std::stoul(parts[2])), static_cast<std::uint32_t>(std::stoul(parts[3])),
                                  parseColor(parts[4]), parseColor(parts[5]), colorSpace);
    }
    if (kind == "stripes") {
        need(6);
        return makeStripesTexture(source, static_cast<std::uint32_t>(std::stoul(parts[2])), static_cast<std::uint32_t>(std::stoul(parts[3])),
                                  parseColor(parts[4]), parseColor(parts[5]), colorSpace);
    }
    if (kind == "noise") {
        need(6);
        return makeNoiseTexture(source, static_cast<std::uint32_t>(std::stoul(parts[2])), static_cast<std::uint32_t>(std::stoul(parts[3])),
                                std::stof(parts[4]), std::stof(parts[5]), colorSpace);
    }
    if (kind == "bump-normal") {
        need(5);
        return makeBumpNormalTexture(source, static_cast<std::uint32_t>(std::stoul(parts[2])), std::stof(parts[3]),
                                     std::stof(parts[4]));
    }
    if (kind == "radial") {
        need(5);
        return makeRadialTexture(source, static_cast<std::uint32_t>(std::stoul(parts[2])), parseColor(parts[3]),
                                 parseColor(parts[4]), colorSpace);
    }
    throw std::runtime_error("unknown procedural texture kind in: " + source);
}

} // namespace nebula
