#pragma once

#include <glm/vec4.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nebula {

// Colour space decides how the GPU interprets the bytes. Colour maps (base
// colour, emissive) are authored in sRGB and must be decoded to linear when
// sampled; data maps (normal, roughness, metallic, AO) are already linear
// values and must NOT be decoded, or lighting maths gets wrong inputs.
enum class TextureColorSpace { Srgb, Linear };

// CPU-side RGBA8 image. The renderer uploads it on first use and caches the
// GPU image by id+version, exactly like MeshData; call touch() after editing
// pixels so it re-uploads. No Vulkan types here: textures are plain data.
//
// Pixel order: row 0 is the BOTTOM of the image (Nebula UVs have v=1 at the
// top, OpenGL-style). loadTexture() flips file images to match, and the
// procedural generators below write in the same convention, so everything
// appears upright on the built-in primitives.
struct TextureData {
    std::string name;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> pixels; // RGBA8, width*height*4 bytes
    TextureColorSpace colorSpace = TextureColorSpace::Srgb;
    // Where this texture came from, for scene serialization: a file path, or
    // a "procedural:..." descriptor the generators below can rebuild. Empty
    // means "not serializable" (built by hand at runtime).
    std::string source;

    TextureData();
    explicit TextureData(std::string textureName);
    [[nodiscard]] std::uint64_t id() const { return id_; }
    [[nodiscard]] std::uint64_t version() const { return version_; }
    void touch() { ++version_; }
    [[nodiscard]] bool valid() const {
        return width > 0 && height > 0 &&
               pixels.size() == static_cast<std::size_t>(width) * height * 4;
    }
    [[nodiscard]] std::size_t byteSize() const { return pixels.size(); }
    // Deep copy with a fresh id (edit/play snapshots; see MeshData::clone).
    [[nodiscard]] std::shared_ptr<TextureData> clone() const;
    // Throws std::invalid_argument if dimensions/pixels are inconsistent.
    void validate() const;

private:
    std::uint64_t id_;
    std::uint64_t version_ = 1;
};

using TexturePtr = std::shared_ptr<TextureData>;

// Load PNG/JPEG/BMP/TGA/GIF/HDR... via the vendored stb_image (public
// domain, third_party/stb). Always converted to RGBA8. Throws
// std::runtime_error with the loader's reason on failure; never returns a
// half-valid texture. `colorSpace` is the caller's decision: pass Srgb for
// base-colour/emissive maps, Linear for data maps.
TexturePtr loadTexture(const std::string& path, TextureColorSpace colorSpace);

// Same decode as loadTexture, from an encoded image (PNG/JPEG/...) already
// in memory: glTF images embedded in a .glb, a bufferView or a data URI.
// `name` labels the texture (logs/editor); `source` stays empty because
// there is no file to reload from. Throws std::runtime_error on failure.
TexturePtr loadTextureFromMemory(const std::string& name, const std::uint8_t* data,
                                 std::size_t size, TextureColorSpace colorSpace);

// Rebuild a texture from a serialized source string: either a
// "procedural:..." descriptor or a file path (relative to the working
// directory). Throws on failure; the scene serializer catches and warns.
TexturePtr resolveTextureSource(const std::string& source, TextureColorSpace colorSpace);

// Procedural textures: real RGBA images generated on the CPU. They exist so
// demos, tests and scene files can use textured materials without binary
// assets in the repository, and they double as readable examples of how a
// texture is just pixels. Each sets `source` so it round-trips through
// scene files. Colours are 0..1 in the texture's own colour space.
TexturePtr makeSolidTexture(std::string name, glm::vec4 color, TextureColorSpace colorSpace);
TexturePtr makeCheckerTexture(std::string name, std::uint32_t size, std::uint32_t cells,
                              glm::vec4 colorA, glm::vec4 colorB, TextureColorSpace colorSpace);
TexturePtr makeStripesTexture(std::string name, std::uint32_t size, std::uint32_t stripes,
                              glm::vec4 colorA, glm::vec4 colorB, TextureColorSpace colorSpace);
// Tileable value-noise fbm in [low, high] greyscale (roughness/AO/metallic
// variation, or tinted by the material colour when used as base colour).
TexturePtr makeNoiseTexture(std::string name, std::uint32_t size, std::uint32_t seed,
                            float low, float high, TextureColorSpace colorSpace);
// Tangent-space normal map of smooth bumps (sinusoidal height field),
// encoded the standard way: RGB = normal*0.5+0.5, +Y up (OpenGL/glTF style).
TexturePtr makeBumpNormalTexture(std::string name, std::uint32_t size, float frequency,
                                 float strength);
// Radial falloff disc: emissive cores, glow sprites, AO blobs.
TexturePtr makeRadialTexture(std::string name, std::uint32_t size, glm::vec4 centerColor,
                             glm::vec4 edgeColor, TextureColorSpace colorSpace);

} // namespace nebula
