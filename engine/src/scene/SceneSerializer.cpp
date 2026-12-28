#include "nebula/scene/SceneSerializer.hpp"

#include "nebula/core/Log.hpp"
#include "nebula/renderer/Texture.hpp"

#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace nebula {
namespace {

std::string quoted(const std::string& value) {
    std::string result = "\"";
    for (char c : value) {
        if (c == '"' || c == '\\') result += '\\';
        result += c;
    }
    return result + '"';
}

struct Token {
    std::string text;
    bool wasQuoted = false;
};

std::vector<Token> tokenize(const std::string& line) {
    std::vector<Token> tokens;
    std::size_t i = 0;
    while (i < line.size()) {
        if (line[i] == ' ' || line[i] == '\t' || line[i] == '\r') {
            ++i;
            continue;
        }
        if (line[i] == '#') break;
        Token token;
        if (line[i] == '"') {
            token.wasQuoted = true;
            ++i;
            while (i < line.size() && line[i] != '"') {
                if (line[i] == '\\' && i + 1 < line.size()) ++i;
                token.text += line[i++];
            }
            ++i; // closing quote
        } else {
            while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '#')
                token.text += line[i++];
        }
        tokens.push_back(std::move(token));
    }
    return tokens;
}

struct Reader {
    const std::vector<Token>& tokens;
    std::size_t index = 0;
    int line = 0;

    bool done() const { return index >= tokens.size(); }
    std::string next() {
        if (done()) fail("unexpected end of line");
        return tokens[index++].text;
    }
    float number() {
        const std::string text = next();
        try {
            return std::stof(text);
        } catch (const std::exception&) {
            fail(std::format("'{}' is not a number", text));
        }
    }
    glm::vec3 vec3() {
        const float x = number();
        const float y = number();
        const float z = number();
        return {x, y, z};
    }
    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error(std::format("scene file line {}: {}", line, message));
    }
};

const char* lightTypeName(LightType type) {
    switch (type) {
    case LightType::Directional: return "directional";
    case LightType::Point: return "point";
    case LightType::Spot: return "spot";
    }
    return "directional";
}

const char* toneMappingName(ToneMapping mode) {
    switch (mode) {
    case ToneMapping::None: return "none";
    case ToneMapping::Reinhard: return "reinhard";
    case ToneMapping::ACES: return "aces";
    }
    return "aces";
}

} // namespace

std::string serializeScene(const Scene& scene) {
    std::ostringstream out;
    out << "nebula-scene 1\n";
    out << std::format("scene {}\n", quoted(scene.name));
    out << std::format("clear {:.4g} {:.4g} {:.4g} {:.4g}\n", scene.clearColor.r,
                       scene.clearColor.g, scene.clearColor.b, scene.clearColor.a);
    out << std::format("ambient {:.4g} {:.4g} {:.4g}\n", scene.ambientLight.r,
                       scene.ambientLight.g, scene.ambientLight.b);
    out << std::format("fog {:.4g} {:.4g} {:.4g} {:.4g}\n", scene.fogColor.r, scene.fogColor.g,
                       scene.fogColor.b, scene.fogDensity);
    // Environment/post (M5) are always written, like clear/ambient/fog
    // above. Older builds warn about and skip these unknown statements, so
    // new files still load there (with default sky/post); older files have
    // no such lines and load here with the defaults.
    const EnvironmentSettings& env = scene.environment;
    out << std::format("environment sky {} zenith {:.4g} {:.4g} {:.4g} horizon {:.4g} {:.4g} "
                       "{:.4g} ground {:.4g} {:.4g} {:.4g} skyIntensity {:.4g} "
                       "ambientIntensity {:.4g}\n",
                       env.skyEnabled ? 1 : 0, env.zenithColor.r, env.zenithColor.g,
                       env.zenithColor.b, env.horizonColor.r, env.horizonColor.g,
                       env.horizonColor.b, env.groundColor.r, env.groundColor.g,
                       env.groundColor.b, env.skyIntensity, env.ambientIntensity);
    out << std::format("post toneMapping {} exposure {:.4g}\n",
                       toneMappingName(scene.post.toneMapping), scene.post.exposure);
    const Camera& camera = scene.camera;
    out << std::format("camera position {:.4g} {:.4g} {:.4g} yaw {:.4g} pitch {:.4g} fov {:.4g} "
                       "near {:.4g} far {:.4g}\n",
                       camera.transform.position.x, camera.transform.position.y,
                       camera.transform.position.z, camera.yawDegrees(), camera.pitchDegrees(),
                       camera.fovYDegrees, camera.nearPlane, camera.farPlane);

    std::unordered_map<EntityId, std::string> names;
    for (const Entity& entity : scene.entities()) names[entity.id] = entity.name;

    for (const Entity& entity : scene.entities()) {
        out << "entity " << quoted(entity.name);
        if (entity.parent != kNoEntity && names.contains(entity.parent))
            out << " parent " << quoted(names[entity.parent]);
        if (entity.mesh) out << " mesh " << entity.mesh->name;
        const glm::vec3 p = entity.transform.position;
        const glm::vec3 e = entity.transform.eulerDegrees();
        const glm::vec3 s = entity.transform.scale;
        out << std::format(" position {:.4g} {:.4g} {:.4g} rotation {:.4g} {:.4g} {:.4g} "
                           "scale {:.4g} {:.4g} {:.4g}",
                           p.x, p.y, p.z, e.x, e.y, e.z, s.x, s.y, s.z);
        const Material& m = entity.material;
        out << std::format(" albedo {:.4g} {:.4g} {:.4g} {:.4g} roughness {:.4g} metallic {:.4g} "
                           "emissive {:.4g} {:.4g} {:.4g} {:.4g}",
                           m.albedo.r, m.albedo.g, m.albedo.b, m.albedo.a, m.roughness, m.metallic,
                           m.emissive.r, m.emissive.g, m.emissive.b, m.emissiveIntensity);
        if (m.unlit) out << " unlit 1";
        // Texture maps serialize by source (file path or procedural:
        // descriptor). Hand-built textures without a source cannot be
        // represented and are reported, not silently dropped.
        const auto writeMap = [&out](const char* key, const TexturePtr& map) {
            if (!map) return;
            if (map->source.empty()) {
                log::warn("serializeScene: texture '{}' has no source; {} not saved",
                          map->name, key);
                return;
            }
            out << ' ' << key << ' ' << quoted(map->source);
        };
        writeMap("baseColorMap", m.baseColorMap);
        writeMap("normalMap", m.normalMap);
        writeMap("roughnessMap", m.roughnessMap);
        writeMap("metallicMap", m.metallicMap);
        writeMap("aoMap", m.aoMap);
        writeMap("emissiveMap", m.emissiveMap);
        if (m.baseColorAlpha) out << " baseColorAlpha 1";
        if (m.uvScale != glm::vec2{1.0f, 1.0f})
            out << std::format(" uvScale {:.4g} {:.4g}", m.uvScale.x, m.uvScale.y);
        if (m.normalScale != 1.0f) out << std::format(" normalScale {:.4g}", m.normalScale);
        if (m.aoStrength != 1.0f) out << std::format(" aoStrength {:.4g}", m.aoStrength);
        if (!entity.visible) out << " visible 0";
        if (entity.editorOnly) out << " editorOnly 1";
        if (entity.light) {
            const Light& l = *entity.light;
            out << std::format(" light {} color {:.4g} {:.4g} {:.4g} intensity {:.4g} "
                               "direction {:.4g} {:.4g} {:.4g} range {:.4g} cone {:.4g} {:.4g}",
                               lightTypeName(l.type), l.color.r, l.color.g, l.color.b, l.intensity,
                               l.direction.x, l.direction.y, l.direction.z, l.range,
                               l.innerAngleDegrees, l.outerAngleDegrees);
            // Shadow fields (M5) go last on the line: an older build stops
            // parsing an entity line at the first unknown key, so putting
            // them at the end means it loses nothing it understands. They
            // are written even when castShadow is off, so tuned settings
            // survive toggling shadows off and saving.
            out << std::format(" castShadow {} shadowMapSize {} shadowExtent {:.4g} "
                               "shadowBias {:.6g} shadowNormalBias {:.6g} "
                               "shadowFilterRadius {:.4g}",
                               l.castShadow ? 1 : 0, l.shadowMapSize, l.shadowExtent,
                               l.shadowBias, l.shadowNormalBias, l.shadowFilterRadius);
        }
        out << '\n';
    }
    return out.str();
}

Scene deserializeScene(const std::string& text) {
    Scene scene;
    std::unordered_map<std::string, EntityId> byName;
    std::istringstream input{text};
    std::string lineText;
    int lineNumber = 0;
    bool headerSeen = false;

    while (std::getline(input, lineText)) {
        ++lineNumber;
        const std::vector<Token> tokens = tokenize(lineText);
        if (tokens.empty()) continue;
        Reader reader{tokens, 0, lineNumber};
        const std::string keyword = reader.next();

        if (keyword == "nebula-scene") {
            headerSeen = true;
            (void)reader.next(); // version; future versions branch here
        } else if (keyword == "scene") {
            scene.name = reader.next();
        } else if (keyword == "clear") {
            const glm::vec3 rgb = reader.vec3();
            scene.clearColor = {rgb, reader.number()};
        } else if (keyword == "ambient") {
            scene.ambientLight = reader.vec3();
        } else if (keyword == "fog") {
            scene.fogColor = reader.vec3();
            scene.fogDensity = reader.number();
        } else if (keyword == "environment") {
            // Key/value pairs, any subset, any order; missing keys keep
            // their defaults, which is what makes pre-M5 files load as-is.
            while (!reader.done()) {
                const std::string key = reader.next();
                if (key == "sky") scene.environment.skyEnabled = reader.number() != 0.0f;
                else if (key == "zenith") scene.environment.zenithColor = reader.vec3();
                else if (key == "horizon") scene.environment.horizonColor = reader.vec3();
                else if (key == "ground") scene.environment.groundColor = reader.vec3();
                else if (key == "skyIntensity")
                    scene.environment.skyIntensity = reader.number();
                else if (key == "ambientIntensity")
                    scene.environment.ambientIntensity = reader.number();
                else {
                    log::warn("scene line {}: ignoring unknown environment key '{}'",
                              lineNumber, key);
                    break; // cannot know how many values it takes; stop this line
                }
            }
        } else if (keyword == "post") {
            while (!reader.done()) {
                const std::string key = reader.next();
                if (key == "toneMapping") {
                    const std::string name = reader.next();
                    if (name == "none") scene.post.toneMapping = ToneMapping::None;
                    else if (name == "reinhard") scene.post.toneMapping = ToneMapping::Reinhard;
                    else if (name == "aces") scene.post.toneMapping = ToneMapping::ACES;
                    else
                        log::warn("scene line {}: unknown toneMapping '{}', keeping {}",
                                  lineNumber, name, toneMappingName(scene.post.toneMapping));
                } else if (key == "exposure") scene.post.exposure = reader.number();
                else {
                    log::warn("scene line {}: ignoring unknown post key '{}'", lineNumber, key);
                    break; // cannot know how many values it takes; stop this line
                }
            }
        } else if (keyword == "camera") {
            float yaw = 0.0f;
            float pitch = 0.0f;
            while (!reader.done()) {
                const std::string key = reader.next();
                if (key == "position") scene.camera.transform.position = reader.vec3();
                else if (key == "yaw") yaw = reader.number();
                else if (key == "pitch") pitch = reader.number();
                else if (key == "fov") scene.camera.fovYDegrees = reader.number();
                else if (key == "near") scene.camera.nearPlane = reader.number();
                else if (key == "far") scene.camera.farPlane = reader.number();
                else log::warn("scene line {}: ignoring unknown camera key '{}'", lineNumber, key);
            }
            scene.camera.rotate(yaw, pitch);
        } else if (keyword == "entity") {
            const std::string name = reader.next();
            Entity& entity = scene.create(name);
            byName[name] = entity.id;
            while (!reader.done()) {
                const std::string key = reader.next();
                if (key == "parent") {
                    const std::string parentName = reader.next();
                    const auto it = byName.find(parentName);
                    if (it == byName.end())
                        reader.fail(std::format("parent '{}' is not defined above", parentName));
                    entity.parent = it->second;
                } else if (key == "mesh") {
                    const std::string meshName = reader.next();
                    entity.mesh = makePrimitive(meshName);
                    if (!entity.mesh)
                        log::warn("scene line {}: mesh '{}' is not a built-in primitive; "
                                  "the application must assign it",
                                  lineNumber, meshName);
                } else if (key == "position") entity.transform.position = reader.vec3();
                else if (key == "rotation") entity.transform.setEulerDegrees(reader.vec3());
                else if (key == "scale") entity.transform.scale = reader.vec3();
                else if (key == "albedo") {
                    const glm::vec3 rgb = reader.vec3();
                    entity.material.albedo = {rgb, reader.number()};
                } else if (key == "roughness") entity.material.roughness = reader.number();
                else if (key == "metallic") entity.material.metallic = reader.number();
                else if (key == "emissive") {
                    entity.material.emissive = reader.vec3();
                    entity.material.emissiveIntensity = reader.number();
                } else if (key == "baseColorMap" || key == "normalMap" ||
                           key == "roughnessMap" || key == "metallicMap" || key == "aoMap" ||
                           key == "emissiveMap") {
                    const std::string source = reader.next();
                    // Colour maps are sRGB; data maps are linear. Decided
                    // here, once, by map role -- never by file type.
                    const bool colourMap = key == "baseColorMap" || key == "emissiveMap";
                    try {
                        TexturePtr map = resolveTextureSource(
                            source, colourMap ? TextureColorSpace::Srgb
                                              : TextureColorSpace::Linear);
                        if (key == "baseColorMap") entity.material.baseColorMap = map;
                        else if (key == "normalMap") entity.material.normalMap = map;
                        else if (key == "roughnessMap") entity.material.roughnessMap = map;
                        else if (key == "metallicMap") entity.material.metallicMap = map;
                        else if (key == "aoMap") entity.material.aoMap = map;
                        else entity.material.emissiveMap = map;
                    } catch (const std::exception& e) {
                        // A missing texture must not lose the whole scene:
                        // warn and keep the scalar material (fallback maps).
                        log::warn("scene line {}: {} '{}' not loaded: {}", lineNumber, key,
                                  source, e.what());
                    }
                } else if (key == "baseColorAlpha")
                    entity.material.baseColorAlpha = reader.number() != 0.0f;
                else if (key == "uvScale") {
                    entity.material.uvScale.x = reader.number();
                    entity.material.uvScale.y = reader.number();
                } else if (key == "normalScale")
                    entity.material.normalScale = reader.number();
                else if (key == "aoStrength")
                    entity.material.aoStrength = reader.number();
                else if (key == "unlit") entity.material.unlit = reader.number() != 0.0f;
                else if (key == "visible") entity.visible = reader.number() != 0.0f;
                else if (key == "editorOnly") entity.editorOnly = reader.number() != 0.0f;
                else if (key == "light") {
                    Light light;
                    const std::string type = reader.next();
                    light.type = type == "point"  ? LightType::Point
                                 : type == "spot" ? LightType::Spot
                                                  : LightType::Directional;
                    entity.light = light;
                } else if (key == "color" && entity.light) entity.light->color = reader.vec3();
                else if (key == "intensity" && entity.light)
                    entity.light->intensity = reader.number();
                else if (key == "direction" && entity.light)
                    entity.light->direction = glm::normalize(reader.vec3());
                else if (key == "range" && entity.light) entity.light->range = reader.number();
                else if (key == "cone" && entity.light) {
                    entity.light->innerAngleDegrees = reader.number();
                    entity.light->outerAngleDegrees = reader.number();
                } else if (key == "castShadow" && entity.light)
                    entity.light->castShadow = reader.number() != 0.0f;
                else if (key == "shadowMapSize" && entity.light)
                    entity.light->shadowMapSize = static_cast<int>(reader.number());
                else if (key == "shadowExtent" && entity.light)
                    entity.light->shadowExtent = reader.number();
                else if (key == "shadowBias" && entity.light)
                    entity.light->shadowBias = reader.number();
                else if (key == "shadowNormalBias" && entity.light)
                    entity.light->shadowNormalBias = reader.number();
                else if (key == "shadowFilterRadius" && entity.light)
                    entity.light->shadowFilterRadius = reader.number();
                else {
                    log::warn("scene line {}: ignoring unknown key '{}'", lineNumber, key);
                    break; // cannot know how many values it takes; stop this line
                }
            }
        } else {
            log::warn("scene line {}: ignoring unknown statement '{}'", lineNumber, keyword);
        }
    }
    if (!headerSeen) throw std::runtime_error("scene file: missing 'nebula-scene 1' header");
    return scene;
}

bool saveScene(const Scene& scene, const std::string& path) {
    std::ofstream file{path};
    if (!file) {
        log::error("saveScene: cannot open '{}' for writing", path);
        return false;
    }
    file << serializeScene(scene);
    return static_cast<bool>(file);
}

Scene loadScene(const std::string& path) {
    std::ifstream file{path};
    if (!file) throw std::runtime_error(std::format("loadScene: cannot open '{}'", path));
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return deserializeScene(buffer.str());
}

} // namespace nebula
