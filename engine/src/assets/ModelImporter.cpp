#include "nebula/assets/ModelImporter.hpp"

#include "nebula/core/Log.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// glm::decompose lives in an experimental extension; enable it for this
// translation unit only (matrix glTF nodes need TRS decomposition).
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

// cgltf is vendored (MIT, third_party/cgltf) for the same reason as
// stb_image: parsing glTF correctly is a project of its own. It is included
// in exactly this one translation unit, warnings silenced locally, and
// nothing outside this file knows it exists. See README-nebula.md there.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wconversion"
#endif
#define CGLTF_IMPLEMENTATION
#include "cgltf.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace nebula {
namespace {

// ---------------------------------------------------------------------------
// Prepared (parsed + built, but not yet in the scene) model. importModel
// builds this whole tree first and only then creates entities, so a throw
// anywhere during parsing/building leaves the scene untouched.
// ---------------------------------------------------------------------------

struct PreparedPrimitive {
    std::string name;
    int primitiveIndex = -1;
    MeshPtr mesh;
    Material material;
};

struct PreparedNode {
    std::string name;
    int nodeIndex = -1;
    Transform transform;
    std::vector<PreparedPrimitive> primitives;
    std::vector<PreparedNode> children;
};

std::string lowerExtension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext;
}

std::string orName(const char* name, const std::string& fallback) {
    return name && name[0] != '\0' ? name : fallback;
}

// Percent-decode a URI path (%20 -> space, ...). cgltf does this for buffer
// URIs inside cgltf_load_buffers, but image URIs are ours to resolve.
std::string percentDecode(const std::string& uri) {
    std::string out;
    out.reserve(uri.size());
    const auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (std::size_t i = 0; i < uri.size(); ++i) {
        if (uri[i] == '%' && i + 2 < uri.size() && hex(uri[i + 1]) >= 0 &&
            hex(uri[i + 2]) >= 0) {
            out.push_back(static_cast<char>(hex(uri[i + 1]) * 16 + hex(uri[i + 2])));
            i += 2;
        } else {
            out.push_back(uri[i]);
        }
    }
    return out;
}

// Decode a "data:...;base64,...." URI. Returns nullopt if it is not a
// base64 data URI or the payload is not valid base64.
std::optional<std::vector<std::uint8_t>> decodeDataUri(const std::string& uri) {
    const std::size_t comma = uri.find(',');
    if (comma == std::string::npos) return std::nullopt;
    if (!uri.substr(0, comma).ends_with(";base64")) return std::nullopt;
    const std::string payload = uri.substr(comma + 1);
    const auto value = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<std::uint8_t> out;
    out.reserve(payload.size() * 3 / 4);
    int accumulator = 0;
    int bits = 0;
    for (const char c : payload) {
        if (c == '=') break;
        const int v = value(c);
        if (v < 0) return std::nullopt;
        accumulator = (accumulator << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(
                static_cast<std::uint8_t>((accumulator >> bits) & 0xff));
        }
    }
    return out;
}

const char* resultText(cgltf_result result) {
    switch (result) {
        case cgltf_result_success: return "success";
        case cgltf_result_data_too_short: return "data too short / truncated";
        case cgltf_result_unknown_format: return "unknown format";
        case cgltf_result_invalid_json: return "invalid JSON";
        case cgltf_result_invalid_gltf: return "invalid glTF structure";
        case cgltf_result_invalid_options: return "invalid options";
        case cgltf_result_file_not_found: return "file not found";
        case cgltf_result_io_error: return "I/O error";
        case cgltf_result_out_of_memory: return "out of memory";
        case cgltf_result_legacy_gltf: return "legacy glTF 1.0 (unsupported)";
        case cgltf_result_max_enum: break;
    }
    return "unknown error";
}

// Extensions this importer actually honours. Anything else in
// extensionsRequired is fatal (the file cannot be rendered correctly
// without it); in extensionsUsed it is a warning.
bool extensionSupported(const std::string& name) {
    return name == "KHR_texture_transform" ||
           name == "KHR_materials_emissive_strength" ||
           name == "KHR_materials_unlit";
}

struct Importer {
    const cgltf_data* data = nullptr;
    std::filesystem::path modelPath;
    std::filesystem::path modelDir;
    ImportReport report;
    std::set<std::string> warnedOnce;
    std::unordered_set<const cgltf_node*> seenNodes;
    std::unordered_map<const cgltf_material*, Material> materials;
    // (image index, colour space) -> texture; null value = failed/skipped,
    // cached so the same broken image warns once, not per material.
    std::map<std::pair<std::size_t, int>, TexturePtr> imageCache;
    // image index -> (roughness, metallic) unpacked from the packed map.
    std::map<std::size_t, std::pair<TexturePtr, TexturePtr>> unpackedCache;

    void warn(std::string message) {
        log::warn("ModelImporter: {}", message);
        report.warnings.push_back(std::move(message));
    }
    void warnOnce(const std::string& key, const std::string& message) {
        if (warnedOnce.insert(key).second) warn(message);
    }

    // -- images / textures -------------------------------------------------

    std::string imageName(const cgltf_image* image, std::size_t index) const {
        return orName(image->name, std::format("Image {}", index));
    }

    // Load (or fetch from cache) one glTF image in one colour space.
    // Returns null on any recoverable problem, after warning.
    TexturePtr loadImage(std::size_t index, TextureColorSpace colorSpace) {
        const auto key = std::make_pair(index, static_cast<int>(colorSpace));
        if (const auto it = imageCache.find(key); it != imageCache.end())
            return it->second;
        TexturePtr texture = loadImageUncached(index, colorSpace);
        if (texture) ++report.textures;
        imageCache.emplace(key, texture);
        return texture;
    }

    TexturePtr loadImageUncached(std::size_t index, TextureColorSpace colorSpace) {
        const cgltf_image& image = data->images[index];
        const std::string name = imageName(&image, index);
        if (image.mime_type && std::string(image.mime_type) != "image/png" &&
            std::string(image.mime_type) != "image/jpeg") {
            warn(std::format("image '{}' has unsupported mimeType '{}'; map skipped",
                             name, image.mime_type));
            return nullptr;
        }
        try {
            if (image.buffer_view) {
                // Embedded (GLB / bufferView): decode from memory, so the
                // texture has no file source to serialize.
                const cgltf_buffer_view& view = *image.buffer_view;
                if (!view.buffer || !view.buffer->data ||
                    view.offset > view.buffer->size ||
                    view.size > view.buffer->size - view.offset) {
                    warn(std::format("image '{}' bufferView is out of range; map skipped",
                                     name));
                    return nullptr;
                }
                const auto* bytes =
                    static_cast<const std::uint8_t*>(view.buffer->data) + view.offset;
                return loadTextureFromMemory(name, bytes, view.size, colorSpace);
            }
            if (image.uri) {
                const std::string uri = image.uri;
                if (uri.starts_with("data:")) {
                    const auto decoded = decodeDataUri(uri);
                    if (!decoded) {
                        warn(std::format("image '{}' has an undecodable data URI; "
                                         "map skipped",
                                         name));
                        return nullptr;
                    }
                    return loadTextureFromMemory(name, decoded->data(), decoded->size(),
                                                 colorSpace);
                }
                if (uri.find("://") != std::string::npos) {
                    warn(std::format("image '{}' is a remote URI ('{}'); remote "
                                     "textures are not fetched, map skipped",
                                     name, uri));
                    return nullptr;
                }
                const std::filesystem::path resolved =
                    modelDir / percentDecode(uri);
                // loadTexture records source = resolved path, so scene
                // serialization can reload it later.
                return loadTexture(resolved.string(), colorSpace);
            }
            warn(std::format("image '{}' has neither uri nor bufferView; map skipped",
                             name));
            return nullptr;
        } catch (const std::exception& e) {
            // Missing/undecodable texture file: warn and continue without
            // the map rather than failing the whole model.
            warn(std::format("image '{}' could not be loaded ({}); map skipped", name,
                             e.what()));
            return nullptr;
        }
    }

    // Resolve a material texture slot to a TextureData (null = no map).
    TexturePtr textureFor(const cgltf_texture_view& view, TextureColorSpace colorSpace,
                          const char* slot) {
        if (!view.texture) return nullptr;
        if (view.texcoord != 0 ||
            (view.has_transform && view.transform.has_texcoord &&
             view.transform.texcoord != 0)) {
            warnOnce("texcoord",
                     "only TEXCOORD_0 is supported; maps referencing another "
                     "UV set will use TEXCOORD_0");
        }
        const cgltf_texture& texture = *view.texture;
        if (texture.sampler &&
            (texture.sampler->wrap_s != cgltf_wrap_mode_repeat ||
             texture.sampler->wrap_t != cgltf_wrap_mode_repeat)) {
            warnOnce("sampler-wrap",
                     "per-texture sampler wrap modes are ignored; Nebula uses "
                     "one shared repeat sampler");
        }
        if (!texture.image) {
            // e.g. KHR_texture_basisu / EXT_texture_webp with no fallback.
            warnOnce(std::format("no-image-{}", slot),
                     std::format("{} texture has no standard image (basis "
                                 "universal / WebP only?); map skipped",
                                 slot));
            return nullptr;
        }
        const std::size_t index = cgltf_image_index(data, texture.image);
        return loadImage(index, colorSpace);
    }

    // Unpack the packed metallic-roughness image (G = roughness,
    // B = metallic) into Nebula's separate single-channel maps.
    std::pair<TexturePtr, TexturePtr> unpackMetallicRoughness(
        const cgltf_texture_view& view) {
        if (!view.texture || !view.texture->image) return {nullptr, nullptr};
        const std::size_t index = cgltf_image_index(data, view.texture->image);
        if (const auto it = unpackedCache.find(index); it != unpackedCache.end())
            return it->second;
        std::pair<TexturePtr, TexturePtr> result{nullptr, nullptr};
        if (const TexturePtr packed = loadImage(index, TextureColorSpace::Linear)) {
            const auto channel = [&](std::size_t offset, const char* suffix) {
                auto out = std::make_shared<TextureData>(
                    std::format("{} ({})", packed->name, suffix));
                out->width = packed->width;
                out->height = packed->height;
                out->colorSpace = TextureColorSpace::Linear;
                out->source.clear(); // derived pixels; re-import rebuilds them
                out->pixels.resize(packed->pixels.size());
                for (std::size_t i = 0; i + 3 < packed->pixels.size(); i += 4) {
                    const std::uint8_t v = packed->pixels[i + offset];
                    out->pixels[i + 0] = v;
                    out->pixels[i + 1] = v;
                    out->pixels[i + 2] = v;
                    out->pixels[i + 3] = 255;
                }
                ++report.textures;
                return out;
            };
            result = {channel(1, "roughness"), channel(2, "metallic")};
        }
        unpackedCache.emplace(index, result);
        return result;
    }

    // -- materials ---------------------------------------------------------

    Material convertMaterial(const cgltf_material* src) {
        if (!src) {
            // glTF's default material: white, fully metallic, fully rough.
            Material material;
            material.name = "Default";
            material.albedo = {1.0f, 1.0f, 1.0f, 1.0f};
            material.metallic = 1.0f;
            material.roughness = 1.0f;
            return material;
        }
        if (const auto it = materials.find(src); it != materials.end())
            return it->second;

        Material material;
        const std::size_t index = cgltf_material_index(data, src);
        material.name = orName(src->name, std::format("Material {}", index));
        material.doubleSided = src->double_sided != 0;
        material.unlit = src->unlit != 0;
        material.alphaCutoff = src->alpha_cutoff;
        switch (src->alpha_mode) {
            case cgltf_alpha_mode_mask: material.alphaMode = AlphaMode::Mask; break;
            case cgltf_alpha_mode_blend: material.alphaMode = AlphaMode::Blend; break;
            default: material.alphaMode = AlphaMode::Opaque; break;
        }

        const cgltf_pbr_metallic_roughness& pbr = src->pbr_metallic_roughness;
        // baseColorFactor / emissiveFactor are already linear in glTF (only
        // the textures are sRGB), so the factors pass through unchanged.
        material.albedo = {pbr.base_color_factor[0], pbr.base_color_factor[1],
                           pbr.base_color_factor[2], pbr.base_color_factor[3]};
        material.metallic = pbr.metallic_factor;
        material.roughness = pbr.roughness_factor;
        material.emissive = {src->emissive_factor[0], src->emissive_factor[1],
                             src->emissive_factor[2]};
        if (src->has_emissive_strength)
            material.emissiveIntensity = src->emissive_strength.emissive_strength;

        std::vector<const cgltf_texture_view*> views;
        const auto track = [&views](const cgltf_texture_view& view) {
            if (view.texture) views.push_back(&view);
        };

        if (src->has_pbr_specular_glossiness && !src->has_pbr_metallic_roughness) {
            // KHR_materials_pbrSpecularGlossiness has no exact metallic-
            // roughness equivalent; approximate with its diffuse colour.
            warnOnce("spec-gloss",
                     "KHR_materials_pbrSpecularGlossiness is approximated as "
                     "metallic-roughness (diffuse colour, roughness = "
                     "1 - glossiness)");
            const auto& sg = src->pbr_specular_glossiness;
            material.albedo = {sg.diffuse_factor[0], sg.diffuse_factor[1],
                               sg.diffuse_factor[2], sg.diffuse_factor[3]};
            material.metallic = 0.0f;
            material.roughness = 1.0f - sg.glossiness_factor;
            material.baseColorMap =
                textureFor(sg.diffuse_texture, TextureColorSpace::Srgb, "base colour");
            track(sg.diffuse_texture);
        } else {
            material.baseColorMap =
                textureFor(pbr.base_color_texture, TextureColorSpace::Srgb, "base colour");
            track(pbr.base_color_texture);
            if (pbr.metallic_roughness_texture.texture &&
                pbr.metallic_roughness_texture.texcoord != 0)
                warnOnce("texcoord",
                         "only TEXCOORD_0 is supported; maps referencing "
                         "another UV set will use TEXCOORD_0");
            if (pbr.metallic_roughness_texture.texture) {
                auto [roughness, metallic] =
                    unpackMetallicRoughness(pbr.metallic_roughness_texture);
                material.roughnessMap = roughness;
                material.metallicMap = metallic;
                track(pbr.metallic_roughness_texture);
            }
        }
        material.normalMap =
            textureFor(src->normal_texture, TextureColorSpace::Linear, "normal");
        if (material.normalMap) material.normalScale = src->normal_texture.scale;
        track(src->normal_texture);
        // Occlusion reads the R channel, which is exactly how Nebula's
        // aoMap works, so the (possibly ORM-packed) image is used as-is.
        material.aoMap =
            textureFor(src->occlusion_texture, TextureColorSpace::Linear, "occlusion");
        if (material.aoMap) material.aoStrength = src->occlusion_texture.scale;
        track(src->occlusion_texture);
        material.emissiveMap =
            textureFor(src->emissive_texture, TextureColorSpace::Srgb, "emissive");
        track(src->emissive_texture);

        if (material.alphaMode == AlphaMode::Opaque) material.albedo.a = 1.0f;
        material.baseColorAlpha =
            material.baseColorMap && material.alphaMode != AlphaMode::Opaque;

        applyTextureTransforms(material, views);
        materials.emplace(src, material);
        return material;
    }

    // KHR_texture_transform: Nebula has one uvScale for every map and no
    // offset/rotation. If every transformed map agrees on a scale and has
    // no offset/rotation, that scale becomes uvScale; otherwise the
    // transform is dropped with a warning (documented exclusion).
    void applyTextureTransforms(Material& material,
                                const std::vector<const cgltf_texture_view*>& views) {
        std::optional<glm::vec2> scale;
        bool representable = true;
        for (const cgltf_texture_view* view : views) {
            if (!view->has_transform) {
                if (scale && (*scale != glm::vec2{1.0f, 1.0f})) representable = false;
                continue;
            }
            const cgltf_texture_transform& t = view->transform;
            if (t.offset[0] != 0.0f || t.offset[1] != 0.0f || t.rotation != 0.0f)
                representable = false;
            const glm::vec2 s{t.scale[0], t.scale[1]};
            if (scale && *scale != s) representable = false;
            scale = s;
        }
        if (!scale) return; // no transforms at all
        if (representable) {
            material.uvScale = *scale;
        } else {
            warnOnce("texture-transform",
                     "KHR_texture_transform offset/rotation or per-map scales "
                     "cannot be represented (Nebula has one uvScale); "
                     "transform ignored");
        }
    }

    // -- geometry ----------------------------------------------------------

    // cgltf's accessor readers trust the file; check bounds ourselves so a
    // malformed model warns/skips instead of reading out of bounds.
    static bool rangeFits(std::size_t offset, std::size_t stride, std::size_t count,
                          std::size_t elementSize, std::size_t limit) {
        if (count == 0) return true;
        if (offset > limit || elementSize > limit - offset) return false;
        const std::size_t room = limit - offset - elementSize;
        return stride == 0 || (count - 1) <= room / stride;
    }

    static bool viewFits(const cgltf_buffer_view* view, std::size_t offset,
                         std::size_t stride, std::size_t count,
                         std::size_t elementSize) {
        if (!view || !view->buffer || !view->buffer->data) return false;
        if (view->offset > view->buffer->size ||
            view->size > view->buffer->size - view->offset)
            return false;
        return rangeFits(offset, stride, count, elementSize, view->size);
    }

    static bool accessorUsable(const cgltf_accessor* accessor) {
        if (!accessor) return false;
        if (accessor->component_type == cgltf_component_type_invalid ||
            accessor->type == cgltf_type_invalid)
            return false;
        const std::size_t elementSize =
            cgltf_calc_size(accessor->type, accessor->component_type);
        if (elementSize == 0) return false;
        if (accessor->buffer_view &&
            !viewFits(accessor->buffer_view, accessor->offset, accessor->stride,
                      accessor->count, elementSize))
            return false;
        if (accessor->is_sparse) {
            const cgltf_accessor_sparse& sparse = accessor->sparse;
            const std::size_t indexSize =
                cgltf_component_size(sparse.indices_component_type);
            if (indexSize == 0) return false;
            if (!viewFits(sparse.indices_buffer_view, sparse.indices_byte_offset,
                          indexSize, sparse.count, indexSize))
                return false;
            // cgltf steps sparse values by accessor->stride, so bound that.
            if (!viewFits(sparse.values_buffer_view, sparse.values_byte_offset,
                          accessor->stride, sparse.count, elementSize))
                return false;
        }
        return true;
    }

    // Unpack an accessor to floats (handles normalized integers, strides
    // and sparse overrides). Empty on failure.
    static std::vector<float> readFloats(const cgltf_accessor* accessor) {
        const std::size_t components = cgltf_num_components(accessor->type);
        std::vector<float> out(accessor->count * components);
        if (cgltf_accessor_unpack_floats(accessor, out.data(), out.size()) !=
            out.size())
            return {};
        return out;
    }

    std::optional<PreparedPrimitive> convertPrimitive(const cgltf_mesh& mesh,
                                                      std::size_t primitiveIndex) {
        const cgltf_primitive& prim = mesh.primitives[primitiveIndex];
        const std::string meshName = orName(mesh.name, "Mesh");
        const std::string name =
            mesh.primitives_count > 1
                ? std::format("{} primitive {}", meshName, primitiveIndex)
                : meshName;
        const auto skip = [&](const std::string& why) {
            warn(std::format("primitive '{}' skipped: {}", name, why));
            return std::nullopt;
        };

        if (prim.has_draco_mesh_compression)
            return skip("KHR_draco_mesh_compression is not supported");
        if (prim.type != cgltf_primitive_type_triangles)
            return skip("only triangle primitives (mode 4) are supported");
        if (prim.targets_count > 0)
            warnOnce("morph", "morph targets are not imported; base meshes only");

        const cgltf_accessor* position =
            cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
        if (!position) return skip("no POSITION attribute");
        if (position->type != cgltf_type_vec3 || position->count == 0)
            return skip("POSITION is not a non-empty VEC3 accessor");
        if (!accessorUsable(position))
            return skip("POSITION accessor is out of range or its buffer is missing");
        const std::size_t vertexCount = position->count;

        const std::vector<float> positions = readFloats(position);
        if (positions.size() != vertexCount * 3)
            return skip("POSITION could not be read");

        // Optional attributes: wrong type/count/bounds degrades to the
        // default for that attribute instead of failing the primitive.
        const auto optionalAttribute = [&](cgltf_attribute_type type,
                                           const char* label) -> const cgltf_accessor* {
            const cgltf_accessor* accessor = cgltf_find_accessor(&prim, type, 0);
            if (!accessor) return nullptr;
            if (accessor->count != vertexCount || !accessorUsable(accessor)) {
                warn(std::format("primitive '{}': {} attribute is malformed and "
                                 "will be ignored",
                                 name, label));
                return nullptr;
            }
            return accessor;
        };

        const cgltf_accessor* normal =
            optionalAttribute(cgltf_attribute_type_normal, "NORMAL");
        if (normal && normal->type != cgltf_type_vec3) normal = nullptr;
        const cgltf_accessor* texcoord =
            optionalAttribute(cgltf_attribute_type_texcoord, "TEXCOORD_0");
        if (texcoord && texcoord->type != cgltf_type_vec2) texcoord = nullptr;
        const cgltf_accessor* color =
            optionalAttribute(cgltf_attribute_type_color, "COLOR_0");
        if (color && color->type != cgltf_type_vec3 &&
            color->type != cgltf_type_vec4)
            color = nullptr;

        const std::vector<float> normals = normal ? readFloats(normal) : std::vector<float>{};
        const std::vector<float> uvs = texcoord ? readFloats(texcoord) : std::vector<float>{};
        const std::vector<float> colors = color ? readFloats(color) : std::vector<float>{};
        const std::size_t colorComponents =
            color ? cgltf_num_components(color->type) : 0;

        auto meshData = std::make_shared<MeshData>(name);
        meshData->vertices.resize(vertexCount);
        for (std::size_t i = 0; i < vertexCount; ++i) {
            Vertex& vertex = meshData->vertices[i];
            vertex.position = {positions[i * 3 + 0], positions[i * 3 + 1],
                               positions[i * 3 + 2]};
            if (normals.size() == vertexCount * 3) {
                const glm::vec3 n{normals[i * 3 + 0], normals[i * 3 + 1],
                                  normals[i * 3 + 2]};
                const float length = glm::length(n);
                vertex.normal =
                    length > 1e-8f ? n / length : glm::vec3{0.0f, 1.0f, 0.0f};
            }
            if (uvs.size() == vertexCount * 2) {
                // glTF UVs have v=0 at the TOP of the image; Nebula UVs
                // have v=1 at the top and loadTexture flips image rows so
                // row 0 is the bottom. Flipping v here (1 - v) makes the
                // two conventions agree: a glTF vertex at (0,0) samples
                // the image's top-left texel, and the image is upright.
                vertex.uv = {uvs[i * 2 + 0], 1.0f - uvs[i * 2 + 1]};
            }
            if (colorComponents > 0 && colors.size() == vertexCount * colorComponents) {
                vertex.color = {colors[i * colorComponents + 0],
                                colors[i * colorComponents + 1],
                                colors[i * colorComponents + 2],
                                colorComponents == 4
                                    ? colors[i * colorComponents + 3]
                                    : 1.0f};
            }
            // TANGENT is intentionally ignored: the shader derives the TBN
            // frame from screen-space derivatives.
        }

        if (prim.indices) {
            const cgltf_accessor* indices = prim.indices;
            if (indices->type != cgltf_type_scalar ||
                (indices->component_type != cgltf_component_type_r_8u &&
                 indices->component_type != cgltf_component_type_r_16u &&
                 indices->component_type != cgltf_component_type_r_32u) ||
                !accessorUsable(indices))
                return skip("index accessor is malformed or out of range");
            std::size_t indexCount = indices->count;
            if (indexCount % 3 != 0) {
                warn(std::format("primitive '{}': index count {} is not a "
                                 "multiple of 3; trailing indices dropped",
                                 name, indexCount));
                indexCount -= indexCount % 3;
            }
            meshData->indices.reserve(indexCount);
            for (std::size_t i = 0; i < indexCount; ++i) {
                const std::size_t index = cgltf_accessor_read_index(indices, i);
                if (index >= vertexCount)
                    return skip(std::format("index {} is out of range ({} vertices)",
                                            index, vertexCount));
                meshData->indices.push_back(static_cast<std::uint32_t>(index));
            }
        } else if (vertexCount % 3 != 0) {
            warn(std::format("primitive '{}': vertex count {} is not a multiple "
                             "of 3; trailing vertices will not be drawn",
                             name, vertexCount));
        }

        if (!normal) {
            warnOnce("no-normals",
                     "some primitives have no NORMAL attribute; smooth "
                     "normals were computed");
            meshData->computeNormals();
        }

        PreparedPrimitive prepared;
        prepared.name = name;
        prepared.primitiveIndex = static_cast<int>(primitiveIndex);
        prepared.mesh = meshData;
        prepared.material = convertMaterial(prim.material);
        ++report.meshes;
        return prepared;
    }

    // -- nodes -------------------------------------------------------------

    Transform nodeTransform(const cgltf_node& node, const std::string& name) {
        Transform transform;
        if (node.has_matrix) {
            // glTF matrices are column-major, same as glm's storage.
            glm::mat4 matrix{1.0f};
            for (int column = 0; column < 4; ++column)
                for (int row = 0; row < 4; ++row)
                    matrix[column][row] = node.matrix[column * 4 + row];
            glm::vec3 scale{1.0f};
            glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
            glm::vec3 translation{0.0f};
            glm::vec3 skew{0.0f};
            glm::vec4 perspective{0.0f};
            if (glm::decompose(matrix, scale, rotation, translation, skew,
                               perspective) &&
                glm::length(skew) < 1e-5f) {
                transform.position = translation;
                transform.rotation = glm::normalize(rotation);
                transform.scale = scale;
            } else {
                // Shear / degenerate matrix cannot be a TRS Transform.
                warn(std::format("node '{}' matrix cannot be decomposed to "
                                 "translation/rotation/scale; identity used",
                                 name));
            }
            return transform;
        }
        if (node.has_translation)
            transform.position = {node.translation[0], node.translation[1],
                                  node.translation[2]};
        if (node.has_rotation) {
            // glTF quaternions are (x, y, z, w); glm::quat is (w, x, y, z).
            const glm::quat rotation{node.rotation[3], node.rotation[0],
                                     node.rotation[1], node.rotation[2]};
            if (glm::length(rotation) > 1e-8f)
                transform.rotation = glm::normalize(rotation);
        }
        if (node.has_scale)
            transform.scale = {node.scale[0], node.scale[1], node.scale[2]};
        return transform;
    }

    std::optional<PreparedNode> convertNode(const cgltf_node& node, int depth) {
        const std::size_t index = cgltf_node_index(data, &node);
        const std::string name = orName(node.name, std::format("Node {}", index));
        if (depth > 256) {
            warn(std::format("node '{}' skipped: hierarchy deeper than 256 levels",
                             name));
            return std::nullopt;
        }
        if (!seenNodes.insert(&node).second) {
            // A node appearing twice (or in a cycle) is invalid glTF; the
            // first occurrence wins so recursion always terminates.
            warn(std::format("node '{}' appears more than once in the scene "
                             "graph; later occurrences skipped",
                             name));
            return std::nullopt;
        }

        if (node.camera)
            warnOnce("camera", "glTF cameras are not imported; camera nodes "
                               "keep only their transform");
        if (node.light)
            warnOnce("light", "glTF lights (KHR_lights_punctual) are not "
                              "imported; light nodes keep only their transform");
        if (node.skin)
            warnOnce("skin", "skins are not imported; skinned meshes import "
                             "in bind pose");
        if (node.weights_count > 0)
            warnOnce("morph", "morph targets are not imported; base meshes only");
        if (node.has_mesh_gpu_instancing)
            warnOnce("instancing",
                     "EXT_mesh_gpu_instancing is not imported; one instance "
                     "per node");

        PreparedNode prepared;
        prepared.name = name;
        prepared.nodeIndex = static_cast<int>(index);
        prepared.transform = nodeTransform(node, name);
        if (node.mesh) {
            for (std::size_t i = 0; i < node.mesh->primitives_count; ++i) {
                if (auto primitive = convertPrimitive(*node.mesh, i))
                    prepared.primitives.push_back(std::move(*primitive));
            }
        }
        for (std::size_t i = 0; i < node.children_count; ++i) {
            if (node.children[i])
                if (auto child = convertNode(*node.children[i], depth + 1))
                    prepared.children.push_back(std::move(*child));
        }
        return prepared;
    }

    // -- scene creation (only after everything above succeeded) ------------

    void createEntities(Scene& scene, const PreparedNode& node, EntityId parent) {
        Entity& entity = scene.create(node.name, parent);
        const EntityId id = entity.id;
        entity.transform = node.transform;
        entity.modelSource = modelPath.string();
        entity.modelNode = node.nodeIndex;
        entity.modelPrimitive = -1;
        ++report.entitiesCreated;
        for (const PreparedPrimitive& primitive : node.primitives) {
            Entity& child = scene.create(primitive.name, id);
            child.mesh = primitive.mesh;
            child.material = primitive.material;
            child.modelSource = modelPath.string();
            child.modelNode = node.nodeIndex;
            child.modelPrimitive = primitive.primitiveIndex;
            ++report.entitiesCreated;
        }
        for (const PreparedNode& child : node.children)
            createEntities(scene, child, id);
    }
};

} // namespace

ImportReport importModel(Scene& scene, const std::string& path, EntityId parent) {
    const std::filesystem::path modelPath{path};
    const std::string extension = lowerExtension(modelPath);
    if (extension != ".gltf" && extension != ".glb")
        throw std::runtime_error(std::format(
            "importModel('{}'): unsupported model format '{}'; supported "
            "formats are .gltf and .glb (glTF 2.0)",
            path, extension.empty() ? "(none)" : extension));
    if (parent != kNoEntity && !scene.find(parent))
        throw std::runtime_error(std::format(
            "importModel('{}'): parent entity {} does not exist", path, parent));

    cgltf_options options{};
    cgltf_data* raw = nullptr;
    cgltf_result result = cgltf_parse_file(&options, path.c_str(), &raw);
    if (result != cgltf_result_success || !raw)
        throw std::runtime_error(std::format("importModel('{}'): could not parse "
                                             "glTF file: {}",
                                             path, resultText(result)));
    const std::unique_ptr<cgltf_data, decltype(&cgltf_free)> data{raw, &cgltf_free};

    // Buffers: GLB-embedded, data URIs, and external files resolved
    // relative to the model (cgltf percent-decodes buffer URIs itself).
    result = cgltf_load_buffers(&options, data.get(), path.c_str());
    if (result != cgltf_result_success) {
        std::string detail;
        for (std::size_t i = 0; i < data->buffers_count; ++i) {
            const cgltf_buffer& buffer = data->buffers[i];
            if (!buffer.data && buffer.uri)
                detail += std::format(" [buffer {}: '{}']", i, buffer.uri);
        }
        throw std::runtime_error(std::format(
            "importModel('{}'): could not load buffers: {}{}", path,
            resultText(result), detail));
    }
    // A buffer with no data and no URI is only legal as the GLB binary
    // chunk; if it is still empty here the file is malformed. (Buffers
    // nobody references are tolerated by accessorUsable instead.)
    for (std::size_t i = 0; i < data->buffers_count; ++i) {
        if (!data->buffers[i].data && data->buffers[i].size > 0 &&
            data->buffers[i].uri == nullptr)
            throw std::runtime_error(std::format(
                "importModel('{}'): buffer {} has no data (missing GLB binary "
                "chunk?)",
                path, i));
    }

    Importer importer;
    importer.data = data.get();
    importer.modelPath = modelPath;
    importer.modelDir = modelPath.parent_path();
    importer.report.path = path;

    std::string unsupportedRequired;
    for (std::size_t i = 0; i < data->extensions_required_count; ++i) {
        const std::string name = data->extensions_required[i];
        if (!extensionSupported(name)) {
            if (!unsupportedRequired.empty()) unsupportedRequired += ", ";
            unsupportedRequired += name;
        }
    }
    if (!unsupportedRequired.empty())
        throw std::runtime_error(std::format(
            "importModel('{}'): unsupported required extension(s): {}", path,
            unsupportedRequired));
    for (std::size_t i = 0; i < data->extensions_used_count; ++i) {
        const std::string name = data->extensions_used[i];
        if (!extensionSupported(name))
            importer.warn(std::format("extension '{}' is not supported; related "
                                      "data will be ignored",
                                      name));
    }
    if (data->animations_count > 0)
        importer.warnOnce("animation",
                          "animations are not imported; the model is static");

    const cgltf_scene* gltfScene =
        data->scene ? data->scene
                    : (data->scenes_count > 0 ? &data->scenes[0] : nullptr);
    if (!gltfScene)
        throw std::runtime_error(
            std::format("importModel('{}'): file contains no scene", path));

    // Build everything before touching the scene (atomic-ish import).
    std::vector<PreparedNode> roots;
    try {
        for (std::size_t i = 0; i < gltfScene->nodes_count; ++i) {
            if (gltfScene->nodes[i])
                if (auto node = importer.convertNode(*gltfScene->nodes[i], 0))
                    roots.push_back(std::move(*node));
        }
    } catch (const std::bad_alloc&) {
        throw std::runtime_error(
            std::format("importModel('{}'): out of memory while importing", path));
    }
    importer.report.materials = importer.materials.size();

    Entity& root = scene.create(modelPath.stem().string(), parent);
    const EntityId rootId = root.id;
    root.modelSource = path;
    root.modelNode = -1;
    root.modelPrimitive = -1;
    importer.report.root = rootId;
    importer.report.entitiesCreated = 1;
    for (const PreparedNode& node : roots)
        importer.createEntities(scene, node, rootId);

    log::info("ModelImporter: imported '{}' ({} entities, {} meshes, {} "
              "materials, {} textures, {} warnings)",
              path, importer.report.entitiesCreated, importer.report.meshes,
              importer.report.materials, importer.report.textures,
              importer.report.warnings.size());
    return std::move(importer.report);
}

} // namespace nebula
