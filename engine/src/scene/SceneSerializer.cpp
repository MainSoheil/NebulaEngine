#include "nebula/scene/SceneSerializer.hpp"

#include "nebula/core/Log.hpp"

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
        if (!entity.visible) out << " visible 0";
        if (entity.editorOnly) out << " editorOnly 1";
        if (entity.light) {
            const Light& l = *entity.light;
            out << std::format(" light {} color {:.4g} {:.4g} {:.4g} intensity {:.4g} "
                               "direction {:.4g} {:.4g} {:.4g} range {:.4g} cone {:.4g} {:.4g}",
                               lightTypeName(l.type), l.color.r, l.color.g, l.color.b, l.intensity,
                               l.direction.x, l.direction.y, l.direction.z, l.range,
                               l.innerAngleDegrees, l.outerAngleDegrees);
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
                } else if (key == "unlit") entity.material.unlit = reader.number() != 0.0f;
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
                } else {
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
