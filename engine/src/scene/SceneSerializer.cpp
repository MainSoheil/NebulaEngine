#include "nebula/scene/SceneSerializer.hpp"

#include "nebula/assets/ModelImporter.hpp"
#include "nebula/physics/PhysicsScene.hpp"
#include "nebula/core/Log.hpp"
#include "nebula/renderer/Texture.hpp"

#include <algorithm>
#include <format>
#include <fstream>
#include <optional>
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
    double numberDouble() {
        const std::string text = next();
        try {
            return std::stod(text);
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

const char* alphaModeName(AlphaMode mode) {
    switch (mode) {
    case AlphaMode::Opaque: return "opaque";
    case AlphaMode::Mask: return "mask";
    case AlphaMode::Blend: return "blend";
    }
    return "opaque";
}

const char* bodyTypeName(physics::BodyType type) {
    switch (type) {
    case physics::BodyType::Dynamic: return "dynamic";
    case physics::BodyType::Kinematic: return "kinematic";
    case physics::BodyType::Static: return "static";
    }
    return "dynamic";
}

const char* jointTypeName(physics::JointType type) {
    switch (type) {
    case physics::JointType::Distance: return "distance";
    case physics::JointType::BallSocket: return "ballSocket";
    case physics::JointType::Hinge: return "hinge";
    case physics::JointType::Prismatic: return "prismatic";
    case physics::JointType::Spring: return "spring";
    }
    return "ballSocket";
}

const char* emitterShapeName(EmitterShape shape) {
    switch (shape) {
    case EmitterShape::Point: return "point";
    case EmitterShape::Cone: return "cone";
    case EmitterShape::Box: return "box";
    }
    return "point";
}

const char* particleBlendName(ParticleBlendMode mode) {
    switch (mode) {
    case ParticleBlendMode::Additive: return "additive";
    case ParticleBlendMode::Alpha: return "alpha";
    }
    return "additive";
}

const char* shapeTypeName(physics::ShapeType shape) {
    switch (shape) {
    case physics::ShapeType::Sphere: return "sphere";
    case physics::ShapeType::Box: return "box";
    case physics::ShapeType::Plane: return "plane";
    case physics::ShapeType::Capsule: return "capsule";
    }
    return "sphere";
}

// Models referenced by a scene file, imported once per distinct path into
// a throwaway scene that primitive entities copy their mesh/material from.
// A failed import is cached too (scene stays empty), so a missing model
// warns once, not once per entity that referenced it.
struct CachedModel {
    std::optional<Scene> scene; // empty = import failed (already warned)
};
using ModelCache = std::unordered_map<std::string, CachedModel>;

// Resolve one entity's `model "<path>" node <n> primitive <p>` reference.
// The reference fields are set unconditionally, so re-saving preserves the
// reference even when the model file is missing. For a primitive entity
// the imported mesh and material are copied over; keys later in the line
// then override them, which is why the serializer writes the model keys
// first and resolution happens as soon as all three values are known.
// Node/root entities (primitive -1) copy nothing -- their transform and
// place in the hierarchy come from the scene file -- but the model is
// still imported (and cached) so a missing file warns even for them.
void resolveModelReference(Entity& entity, const std::string& path, int node, int primitive,
                           ModelCache& cache, int lineNumber) {
    entity.modelSource = path;
    entity.modelNode = node;
    entity.modelPrimitive = primitive;

    const auto [it, inserted] = cache.try_emplace(path);
    if (inserted) {
        Scene imported;
        try {
            (void)importModel(imported, path);
            it->second.scene = std::move(imported);
        } catch (const std::exception& e) {
            // A missing model must not lose the whole scene (same rule as
            // missing textures): warn, keep the entity, keep the reference.
            log::warn("scene line {}: model '{}' not loaded: {}; entities referencing it "
                      "keep their transforms and material overrides but have no mesh",
                      lineNumber, path, e.what());
        }
    }
    if (!it->second.scene || primitive < 0) return;
    for (const Entity& candidate : it->second.scene->entities()) {
        if (candidate.modelNode == node && candidate.modelPrimitive == primitive) {
            entity.mesh = candidate.mesh;
            entity.material = candidate.material;
            return;
        }
    }
    log::warn("scene line {}: model '{}' has no node {} primitive {} (the model file may "
              "have changed); entity '{}' keeps its reference but has no mesh",
              lineNumber, path, node, primitive, entity.name);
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
    // MSAA/bloom keys (M10) append after exposure: an older build's post
    // parser stops at the first unknown key, keeping toneMapping/exposure.
    out << std::format("post toneMapping {} exposure {:.4g} msaa {} bloom {} "
                       "bloomThreshold {:.4g} bloomSoftKnee {:.4g} "
                       "bloomIntensity {:.4g} bloomRadius {:.4g}\n",
                       toneMappingName(scene.post.toneMapping), scene.post.exposure,
                       scene.post.msaaSamples, scene.post.bloomEnabled ? 1 : 0,
                       scene.post.bloomThreshold, scene.post.bloomSoftKnee,
                       scene.post.bloomIntensity, scene.post.bloomRadius);
    // Physics settings (M7), always written like environment/post. Older
    // builds warn about and skip the unknown statement.
    const physics::PhysicsSettings& phys = scene.physics;
    out << std::format("physicsSettings gravity {:.6g} {:.6g} {:.6g} nBody {} G {:.6g} "
                       "softening {:.6g} integrator {} fixedDt {:.6g} "
                       "solverIterations {} jointIterations {} positionIterations {} "
                       "contactMargin {:.6g} enableCcd {} warmStarting {}\n",
                       phys.gravity.x, phys.gravity.y, phys.gravity.z,
                       phys.nBodyGravity ? 1 : 0, phys.gravitationalConstant,
                       phys.softeningSquared,
                       phys.integrator == physics::Integrator::LeapfrogKdk ? "leapfrog"
                                                                           : "euler",
                       phys.fixedDt, phys.solverIterations, phys.jointIterations,
                       phys.positionIterations, phys.contactMargin,
                       phys.enableCcd ? 1 : 0, phys.warmStarting ? 1 : 0);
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
        // Imported entities reference their model instead of naming a mesh.
        // The model keys go early -- before transform and material -- so on
        // load the re-imported mesh/material land first and the keys that
        // follow apply as overrides (see resolveModelReference). An older
        // build stops parsing the line at the unknown `model` key, keeping
        // the entity and its parent but losing the rest of the line.
        const bool modelEntity = !entity.modelSource.empty();
        if (modelEntity) {
            out << " model " << quoted(entity.modelSource) << " node " << entity.modelNode
                << " primitive " << entity.modelPrimitive;
        } else if (entity.mesh && !entity.cloth && !entity.softBody) {
            out << " mesh " << entity.mesh->name;
        }
        // Cloth/soft entities write no mesh name: their mesh is a preview
        // regenerated from the component on load (and a dynamic simulation
        // mesh during Play), never authored geometry.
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
        // For model entities the scalar fields below are written even at
        // their defaults: on load they override the re-imported material,
        // so an override that returns a field to its default (unlit off,
        // alphaMode opaque, doubleSided off, ...) must still be written or
        // the imported value would silently come back. Plain entities keep
        // the terse form (defaults omitted).
        if (m.unlit || modelEntity) out << " unlit " << (m.unlit ? 1 : 0);
        // Texture maps serialize by source (file path or procedural:
        // descriptor). Hand-built textures without a source cannot be
        // represented and are reported, not silently dropped -- except on
        // model entities, where a source-less map is normally the imported
        // embedded/unpacked map that re-importing restores, so warning
        // would be noise on every save.
        const auto writeMap = [&out, modelEntity](const char* key, const TexturePtr& map) {
            if (!map) return;
            if (map->source.empty()) {
                if (!modelEntity)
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
        if (m.baseColorAlpha || modelEntity)
            out << " baseColorAlpha " << (m.baseColorAlpha ? 1 : 0);
        if (modelEntity || m.uvScale != glm::vec2{1.0f, 1.0f})
            out << std::format(" uvScale {:.4g} {:.4g}", m.uvScale.x, m.uvScale.y);
        if (modelEntity || m.normalScale != 1.0f)
            out << std::format(" normalScale {:.4g}", m.normalScale);
        if (modelEntity || m.aoStrength != 1.0f)
            out << std::format(" aoStrength {:.4g}", m.aoStrength);
        if (!entity.visible) out << " visible 0";
        if (entity.editorOnly) out << " editorOnly 1";
        // Alpha mode / double-sided (M6), after the maps and before the
        // light keys. Written whenever they differ from the defaults --
        // and always for model entities, so overriding an imported
        // mask/blend/double-sided material back to opaque/single-sided
        // survives the re-import on load. An older build stops parsing
        // the line at `alphaMode`/`doubleSided`, so on a light entity it
        // would lose the light keys after them; everything before them
        // (transform, material, visibility) is kept.
        if (modelEntity || m.alphaMode != AlphaMode::Opaque)
            out << std::format(" alphaMode {} alphaCutoff {:.4g}", alphaModeName(m.alphaMode),
                               m.alphaCutoff);
        if (modelEntity || m.doubleSided)
            out << " doubleSided " << (m.doubleSided ? 1 : 0);
        if (entity.light) {
            const Light& l = *entity.light;
            out << std::format(" light {} color {:.4g} {:.4g} {:.4g} intensity {:.4g} "
                               "direction {:.4g} {:.4g} {:.4g} range {:.4g} cone {:.4g} {:.4g}",
                               lightTypeName(l.type), l.color.r, l.color.g, l.color.b, l.intensity,
                               l.direction.x, l.direction.y, l.direction.z, l.range,
                               l.innerAngleDegrees, l.outerAngleDegrees);
            // Shadow fields (M5) go last on the line: an older build stops
            // parsing an entity line at the first unknown key, so putting
            // them at the end means a build that reaches the light keys
            // loses nothing it understands before them. They are written
            // even when castShadow is off, so tuned settings survive
            // toggling shadows off and saving.
            out << std::format(" castShadow {} shadowMapSize {} shadowExtent {:.4g} "
                               "shadowBias {:.6g} shadowNormalBias {:.6g} "
                               "shadowFilterRadius {:.4g}",
                               l.castShadow ? 1 : 0, l.shadowMapSize, l.shadowExtent,
                               l.shadowBias, l.shadowNormalBias, l.shadowFilterRadius);
        }
        // Physics component (M7) goes last on the line, for the same
        // older-build reason as the shadow keys: everything before it is
        // kept by a build that stops at the unknown `physics` key.
        if (entity.physics) {
            const physics::PhysicsComponent& c = *entity.physics;
            out << std::format(
                " physics {} {} mass {:.6g} radius {:.6g} halfExtents {:.6g} {:.6g} {:.6g} "
                "planeNormal {:.6g} {:.6g} {:.6g} restitution {:.6g} friction {:.6g} "
                "gravityScale {:.6g} linearDamping {:.6g} angularDamping {:.6g} "
                "velocity {:.6g} {:.6g} {:.6g} angularVelocity {:.6g} {:.6g} {:.6g} "
                "collide {} allowSleep {} capsuleHalfHeight {:.6g}",
                bodyTypeName(c.type), shapeTypeName(c.shape), c.mass, c.radius,
                c.halfExtents.x, c.halfExtents.y, c.halfExtents.z, c.planeNormal.x,
                c.planeNormal.y, c.planeNormal.z, c.restitution, c.friction,
                c.gravityScale, c.linearDamping, c.angularDamping, c.initialVelocity.x,
                c.initialVelocity.y, c.initialVelocity.z, c.initialAngularVelocity.x,
                c.initialAngularVelocity.y, c.initialAngularVelocity.z,
                c.collide ? 1 : 0, c.allowSleep ? 1 : 0, c.capsuleHalfHeight);
            out << " ccd " << (c.ccd ? 1 : 0);
        }
        // Joints / cloth / soft body (M8) go after the physics keys, last
        // on the line: an older build stops at the first unknown key and
        // keeps everything before it. Joint targets serialize by entity
        // name (empty = world frame), like parents.
        for (const physics::JointComponent& joint : entity.joints) {
            out << std::format(
                " joint {} jointTarget {} jointAnchor {:.6g} {:.6g} {:.6g} "
                "jointTargetAnchor {:.6g} {:.6g} {:.6g} jointAxis {:.6g} {:.6g} {:.6g} "
                "jointTargetAxis {:.6g} {:.6g} {:.6g} jointRestLength {:.6g} "
                "jointLimits {} {:.6g} {:.6g} jointStiffness {:.6g} jointDamping {:.6g} "
                "jointBreakForce {:.6g} jointBaumgarte {:.6g}",
                jointTypeName(joint.type), quoted(joint.target), joint.anchor.x,
                joint.anchor.y, joint.anchor.z, joint.targetAnchor.x,
                joint.targetAnchor.y, joint.targetAnchor.z, joint.axis.x, joint.axis.y,
                joint.axis.z, joint.targetAxis.x, joint.targetAxis.y, joint.targetAxis.z,
                joint.restLength, joint.enableLimits ? 1 : 0, joint.minLimit,
                joint.maxLimit, joint.stiffness, joint.damping, joint.breakForce,
                joint.baumgarte);
        }
        if (entity.cloth) {
            const physics::ClothDefinition& d = entity.cloth->definition;
            out << std::format(
                " cloth {} {} {:.6g} clothParticleMass {:.6g} "
                "clothStructuralCompliance {:.6g} clothShearCompliance {:.6g} "
                "clothBendCompliance {:.6g} clothDamping {:.6g} "
                "clothWind {:.6g} {:.6g} {:.6g} clothWindDrag {:.6g} "
                "clothThickness {:.6g} clothFriction {:.6g} clothSubsteps {} "
                "clothSelfCollision {} clothPinTopRow {} clothInitialVelocity "
                "{:.6g} {:.6g} {:.6g} clothPinned {}",
                d.columns, d.rows, d.spacing, d.particleMass, d.structuralCompliance,
                d.shearCompliance, d.bendCompliance, d.damping, d.windVelocity.x,
                d.windVelocity.y, d.windVelocity.z, d.windDrag, d.thickness, d.friction,
                d.substeps, d.selfCollision ? 1 : 0, d.pinTopRow ? 1 : 0,
                d.initialVelocity.x, d.initialVelocity.y, d.initialVelocity.z,
                d.pinnedIndices.size());
            for (const int index : d.pinnedIndices) out << ' ' << index;
        }
        if (entity.softBody) {
            const physics::SoftBodyDefinition& d = entity.softBody->definition;
            out << std::format(
                " softBody {} {:.6g} {:.6g} {:.6g} softParticleMass {:.6g} "
                "softCompliance {:.6g} softShearCompliance {:.6g} "
                "softPressureCompliance {:.6g} softDamping {:.6g} "
                "softThickness {:.6g} softFriction {:.6g} softSubsteps {} "
                "softInitialVelocity {:.6g} {:.6g} {:.6g}",
                d.resolution, d.size.x, d.size.y, d.size.z, d.particleMass,
                d.compliance, d.shearCompliance, d.pressureCompliance, d.damping,
                d.thickness, d.friction, d.substeps, d.initialVelocity.x,
                d.initialVelocity.y, d.initialVelocity.z);
        }
        // GPU particles / instancing (M9) go after the M8 keys, last on
        // the line: an older build stops at the first unknown key and
        // keeps everything before it.
        if (entity.particles) {
            const ParticleComponent& pc = *entity.particles;
            out << std::format(
                " particles {} {:.6g} {:.6g} particleShape {} particleConeAngle {:.6g} "
                "particleBoxExtents {:.6g} {:.6g} {:.6g} particleDirection {:.6g} {:.6g} "
                "{:.6g} particleSpeed {:.6g} particleSpeedJitter {:.6g} "
                "particleLifetimeJitter {:.6g} particleGravity {:.6g} {:.6g} {:.6g} "
                "particleDrag {:.6g} particleAttractor {:.6g} {:.6g} {:.6g} {:.6g} "
                "particleRepulsor {:.6g} {:.6g} {:.6g} {:.6g} particlePlane {} {:.6g} "
                "particleRestitution {:.6g} particleBounceFriction {:.6g} "
                "particleSphere {:.6g} {:.6g} {:.6g} {:.6g} particleSize {:.6g} {:.6g} "
                "particleStartColor {:.6g} {:.6g} {:.6g} {:.6g} particleEndColor {:.6g} "
                "{:.6g} {:.6g} {:.6g} particleBlend {} particleLooping {} "
                "particleWorldSpace {} particleSeed {} particleCullingRadius {:.6g}",
                pc.maxParticles, pc.emissionRate, pc.lifetime, emitterShapeName(pc.shape),
                pc.coneAngleDegrees, pc.boxExtents.x, pc.boxExtents.y, pc.boxExtents.z,
                pc.direction.x, pc.direction.y, pc.direction.z, pc.speed, pc.speedJitter,
                pc.lifetimeJitter, pc.gravity.x, pc.gravity.y, pc.gravity.z, pc.drag,
                pc.attractorOffset.x, pc.attractorOffset.y, pc.attractorOffset.z,
                pc.attractorStrength, pc.repulsorOffset.x, pc.repulsorOffset.y,
                pc.repulsorOffset.z, pc.repulsorStrength, pc.collidePlane ? 1 : 0,
                pc.planeHeight, pc.restitution, pc.bounceFriction, pc.sphereOffset.x,
                pc.sphereOffset.y, pc.sphereOffset.z, pc.sphereRadius, pc.startSize, pc.endSize,
                pc.startColor.r, pc.startColor.g, pc.startColor.b, pc.startColor.a,
                pc.endColor.r, pc.endColor.g, pc.endColor.b, pc.endColor.a,
                particleBlendName(pc.blendMode), pc.looping ? 1 : 0, pc.worldSpace ? 1 : 0,
                pc.seed, pc.cullingRadius);
        }
        if (entity.instancing) {
            const InstancingComponent& in = *entity.instancing;
            out << std::format(
                " instancing {} {} {} instancingSpacing {:.6g} instancingJitter {:.6g} "
                "instancingScale {:.6g} {:.6g} instancingRotationJitter {:.6g} "
                "instancingColorA {:.6g} {:.6g} {:.6g} {:.6g} instancingColorB {:.6g} "
                "{:.6g} {:.6g} {:.6g} instancingSeed {} instancingCastShadow {}",
                in.columns, in.rows, in.layers, in.spacing, in.jitter, in.scaleMin,
                in.scaleMax, in.rotationJitterDegrees, in.colorA.r, in.colorA.g,
                in.colorA.b, in.colorA.a, in.colorB.r, in.colorB.g, in.colorB.b,
                in.colorB.a, in.seed, in.castShadow ? 1 : 0);
        }
        if (entity.nbody) {
            const NBodyComponent& nb = *entity.nbody;
            out << std::format(
                " nbody {} {:.6g} nbodySoftening {:.6g} nbodyDisc {:.6g} {:.6g} "
                "nbodyCentralMass {:.6g} nbodyBodyMass {:.6g} nbodyTimeScale {:.6g} "
                "nbodySubsteps {} nbodySize {:.6g} nbodyInnerColor {:.6g} {:.6g} "
                "{:.6g} {:.6g} nbodyOuterColor {:.6g} {:.6g} {:.6g} {:.6g} "
                "nbodySeed {}",
                nb.bodyCount, nb.gravitationalConstant, nb.softening, nb.discRadius,
                nb.discThickness, nb.centralMass, nb.bodyMass, nb.timeScale,
                nb.substeps, nb.particleSize, nb.innerColor.r, nb.innerColor.g,
                nb.innerColor.b, nb.innerColor.a, nb.outerColor.r, nb.outerColor.g,
                nb.outerColor.b, nb.outerColor.a, nb.seed);
        }
        out << '\n';
    }
    return out.str();
}

Scene deserializeScene(const std::string& text) {
    Scene scene;
    std::unordered_map<std::string, EntityId> byName;
    ModelCache modelCache; // model path -> re-imported scene, once per file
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
                else if (key == "msaa")
                    scene.post.msaaSamples = static_cast<int>(reader.number());
                else if (key == "bloom")
                    scene.post.bloomEnabled = reader.number() != 0.0f;
                else if (key == "bloomThreshold")
                    scene.post.bloomThreshold = reader.number();
                else if (key == "bloomSoftKnee")
                    scene.post.bloomSoftKnee = reader.number();
                else if (key == "bloomIntensity")
                    scene.post.bloomIntensity = reader.number();
                else if (key == "bloomRadius")
                    scene.post.bloomRadius = reader.number();
                else {
                    log::warn("scene line {}: ignoring unknown post key '{}'", lineNumber, key);
                    break; // cannot know how many values it takes; stop this line
                }
            }
        } else if (keyword == "physicsSettings") {
            while (!reader.done()) {
                const std::string key = reader.next();
                if (key == "gravity") {
                    const glm::vec3 g = reader.vec3();
                    scene.physics.gravity = {g.x, g.y, g.z};
                } else if (key == "nBody")
                    scene.physics.nBodyGravity = reader.number() != 0.0f;
                else if (key == "G")
                    scene.physics.gravitationalConstant = reader.numberDouble();
                else if (key == "softening")
                    scene.physics.softeningSquared = reader.numberDouble();
                else if (key == "integrator") {
                    const std::string name = reader.next();
                    if (name == "leapfrog")
                        scene.physics.integrator = physics::Integrator::LeapfrogKdk;
                    else if (name == "euler")
                        scene.physics.integrator = physics::Integrator::SemiImplicitEuler;
                    else
                        log::warn("scene line {}: unknown integrator '{}', keeping leapfrog",
                                  lineNumber, name);
                } else if (key == "fixedDt")
                    scene.physics.fixedDt = reader.numberDouble();
                else if (key == "solverIterations")
                    scene.physics.solverIterations = static_cast<int>(reader.number());
                else if (key == "jointIterations")
                    scene.physics.jointIterations = static_cast<int>(reader.number());
                else if (key == "positionIterations")
                    scene.physics.positionIterations = static_cast<int>(reader.number());
                else if (key == "contactMargin")
                    scene.physics.contactMargin = reader.numberDouble();
                else if (key == "enableCcd")
                    scene.physics.enableCcd = reader.number() != 0.0f;
                else if (key == "warmStarting")
                    scene.physics.warmStarting = reader.number() != 0.0f;
                else {
                    log::warn("scene line {}: ignoring unknown physicsSettings key '{}'",
                              lineNumber, key);
                    break;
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
            // Pending `model "<path>" node <n> primitive <p>` reference.
            // Resolved the moment all three values are known (the
            // serializer writes them consecutively, before transform and
            // material), so the material keys later in the line override
            // the imported material instead of being clobbered by it.
            std::string pendingModel;
            int pendingNode = -1;
            int pendingPrimitive = -1;
            bool haveModel = false;
            bool haveNode = false;
            bool havePrimitive = false;
            bool modelResolved = false;
            const auto maybeResolveModel = [&] {
                if (haveModel && haveNode && havePrimitive && !modelResolved) {
                    modelResolved = true;
                    resolveModelReference(entity, pendingModel, pendingNode, pendingPrimitive,
                                          modelCache, lineNumber);
                }
            };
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
                } else if (key == "model") {
                    pendingModel = reader.next();
                    haveModel = true;
                    haveNode = havePrimitive = modelResolved = false;
                    maybeResolveModel();
                } else if (key == "node") {
                    pendingNode = static_cast<int>(reader.number());
                    haveNode = true;
                    maybeResolveModel();
                } else if (key == "primitive") {
                    pendingPrimitive = static_cast<int>(reader.number());
                    havePrimitive = true;
                    maybeResolveModel();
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
                else if (key == "alphaMode") {
                    const std::string mode = reader.next();
                    if (mode == "opaque") entity.material.alphaMode = AlphaMode::Opaque;
                    else if (mode == "mask") entity.material.alphaMode = AlphaMode::Mask;
                    else if (mode == "blend") entity.material.alphaMode = AlphaMode::Blend;
                    else
                        log::warn("scene line {}: unknown alphaMode '{}', keeping {}",
                                  lineNumber, mode, alphaModeName(entity.material.alphaMode));
                } else if (key == "alphaCutoff")
                    entity.material.alphaCutoff = reader.number();
                else if (key == "doubleSided")
                    entity.material.doubleSided = reader.number() != 0.0f;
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
                else if (key == "physics") {
                    physics::PhysicsComponent component;
                    const std::string type = reader.next();
                    component.type = type == "static"    ? physics::BodyType::Static
                                     : type == "kinematic" ? physics::BodyType::Kinematic
                                                           : physics::BodyType::Dynamic;
                    const std::string shape = reader.next();
                    component.shape = shape == "box"      ? physics::ShapeType::Box
                                      : shape == "plane"   ? physics::ShapeType::Plane
                                      : shape == "capsule" ? physics::ShapeType::Capsule
                                                           : physics::ShapeType::Sphere;
                    entity.physics = component;
                } else if (key == "mass" && entity.physics)
                    entity.physics->mass = reader.numberDouble();
                else if (key == "radius" && entity.physics)
                    entity.physics->radius = reader.numberDouble();
                else if (key == "halfExtents" && entity.physics) {
                    const glm::vec3 v = reader.vec3();
                    entity.physics->halfExtents = {v.x, v.y, v.z};
                } else if (key == "planeNormal" && entity.physics) {
                    const glm::vec3 v = reader.vec3();
                    entity.physics->planeNormal = {v.x, v.y, v.z};
                } else if (key == "restitution" && entity.physics)
                    entity.physics->restitution = reader.numberDouble();
                else if (key == "friction" && entity.physics)
                    entity.physics->friction = reader.numberDouble();
                else if (key == "gravityScale" && entity.physics)
                    entity.physics->gravityScale = reader.numberDouble();
                else if (key == "linearDamping" && entity.physics)
                    entity.physics->linearDamping = reader.numberDouble();
                else if (key == "angularDamping" && entity.physics)
                    entity.physics->angularDamping = reader.numberDouble();
                else if (key == "velocity" && entity.physics) {
                    const glm::vec3 v = reader.vec3();
                    entity.physics->initialVelocity = {v.x, v.y, v.z};
                } else if (key == "angularVelocity" && entity.physics) {
                    const glm::vec3 v = reader.vec3();
                    entity.physics->initialAngularVelocity = {v.x, v.y, v.z};
                } else if (key == "collide" && entity.physics)
                    entity.physics->collide = reader.number() != 0.0f;
                else if (key == "allowSleep" && entity.physics)
                    entity.physics->allowSleep = reader.number() != 0.0f;
                else if (key == "capsuleHalfHeight" && entity.physics)
                    entity.physics->capsuleHalfHeight = reader.numberDouble();
                else if (key == "ccd" && entity.physics)
                    entity.physics->ccd = reader.number() != 0.0f;
                else if (key == "joint") {
                    physics::JointComponent joint;
                    const std::string type = reader.next();
                    joint.type = type == "distance"    ? physics::JointType::Distance
                                 : type == "hinge"     ? physics::JointType::Hinge
                                 : type == "prismatic" ? physics::JointType::Prismatic
                                 : type == "spring"    ? physics::JointType::Spring
                                                       : physics::JointType::BallSocket;
                    entity.joints.push_back(joint);
                } else if (key == "jointTarget" && !entity.joints.empty())
                    entity.joints.back().target = reader.next();
                else if (key == "jointAnchor" && !entity.joints.empty()) {
                    const glm::vec3 v = reader.vec3();
                    entity.joints.back().anchor = {v.x, v.y, v.z};
                } else if (key == "jointTargetAnchor" && !entity.joints.empty()) {
                    const glm::vec3 v = reader.vec3();
                    entity.joints.back().targetAnchor = {v.x, v.y, v.z};
                } else if (key == "jointAxis" && !entity.joints.empty()) {
                    const glm::vec3 v = reader.vec3();
                    entity.joints.back().axis = {v.x, v.y, v.z};
                } else if (key == "jointTargetAxis" && !entity.joints.empty()) {
                    const glm::vec3 v = reader.vec3();
                    entity.joints.back().targetAxis = {v.x, v.y, v.z};
                } else if (key == "jointRestLength" && !entity.joints.empty())
                    entity.joints.back().restLength = reader.numberDouble();
                else if (key == "jointLimits" && !entity.joints.empty()) {
                    entity.joints.back().enableLimits = reader.number() != 0.0f;
                    entity.joints.back().minLimit = reader.numberDouble();
                    entity.joints.back().maxLimit = reader.numberDouble();
                } else if (key == "jointStiffness" && !entity.joints.empty())
                    entity.joints.back().stiffness = reader.numberDouble();
                else if (key == "jointDamping" && !entity.joints.empty())
                    entity.joints.back().damping = reader.numberDouble();
                else if (key == "jointBreakForce" && !entity.joints.empty())
                    entity.joints.back().breakForce = reader.numberDouble();
                else if (key == "jointBaumgarte" && !entity.joints.empty())
                    entity.joints.back().baumgarte = reader.numberDouble();
                else if (key == "cloth") {
                    physics::ClothComponent cloth;
                    cloth.definition.columns = static_cast<int>(reader.number());
                    cloth.definition.rows = static_cast<int>(reader.number());
                    cloth.definition.spacing = reader.numberDouble();
                    cloth.definition.name = entity.name;
                    entity.cloth = cloth;
                } else if (key == "clothParticleMass" && entity.cloth)
                    entity.cloth->definition.particleMass = reader.numberDouble();
                else if (key == "clothStructuralCompliance" && entity.cloth)
                    entity.cloth->definition.structuralCompliance =
                        reader.numberDouble();
                else if (key == "clothShearCompliance" && entity.cloth)
                    entity.cloth->definition.shearCompliance = reader.numberDouble();
                else if (key == "clothBendCompliance" && entity.cloth)
                    entity.cloth->definition.bendCompliance = reader.numberDouble();
                else if (key == "clothDamping" && entity.cloth)
                    entity.cloth->definition.damping = reader.numberDouble();
                else if (key == "clothWind" && entity.cloth) {
                    const glm::vec3 v = reader.vec3();
                    entity.cloth->definition.windVelocity = {v.x, v.y, v.z};
                } else if (key == "clothWindDrag" && entity.cloth)
                    entity.cloth->definition.windDrag = reader.numberDouble();
                else if (key == "clothThickness" && entity.cloth)
                    entity.cloth->definition.thickness = reader.numberDouble();
                else if (key == "clothFriction" && entity.cloth)
                    entity.cloth->definition.friction = reader.numberDouble();
                else if (key == "clothSubsteps" && entity.cloth)
                    entity.cloth->definition.substeps =
                        static_cast<int>(reader.number());
                else if (key == "clothSelfCollision" && entity.cloth)
                    entity.cloth->definition.selfCollision = reader.number() != 0.0f;
                else if (key == "clothPinTopRow" && entity.cloth)
                    entity.cloth->definition.pinTopRow = reader.number() != 0.0f;
                else if (key == "clothInitialVelocity" && entity.cloth) {
                    const glm::vec3 v = reader.vec3();
                    entity.cloth->definition.initialVelocity = {v.x, v.y, v.z};
                } else if (key == "clothPinned" && entity.cloth) {
                    const int count = static_cast<int>(reader.number());
                    entity.cloth->definition.pinnedIndices.clear();
                    for (int i = 0; i < count; ++i)
                        entity.cloth->definition.pinnedIndices.push_back(
                            static_cast<int>(reader.number()));
                } else if (key == "softBody") {
                    physics::SoftBodyComponent soft;
                    soft.definition.resolution = static_cast<int>(reader.number());
                    const glm::vec3 size = reader.vec3();
                    soft.definition.size = {size.x, size.y, size.z};
                    soft.definition.name = entity.name;
                    entity.softBody = soft;
                } else if (key == "softParticleMass" && entity.softBody)
                    entity.softBody->definition.particleMass = reader.numberDouble();
                else if (key == "softCompliance" && entity.softBody)
                    entity.softBody->definition.compliance = reader.numberDouble();
                else if (key == "softShearCompliance" && entity.softBody)
                    entity.softBody->definition.shearCompliance = reader.numberDouble();
                else if (key == "softPressureCompliance" && entity.softBody)
                    entity.softBody->definition.pressureCompliance =
                        reader.numberDouble();
                else if (key == "softDamping" && entity.softBody)
                    entity.softBody->definition.damping = reader.numberDouble();
                else if (key == "softThickness" && entity.softBody)
                    entity.softBody->definition.thickness = reader.numberDouble();
                else if (key == "softFriction" && entity.softBody)
                    entity.softBody->definition.friction = reader.numberDouble();
                else if (key == "softSubsteps" && entity.softBody)
                    entity.softBody->definition.substeps =
                        static_cast<int>(reader.number());
                else if (key == "softInitialVelocity" && entity.softBody) {
                    const glm::vec3 v = reader.vec3();
                    entity.softBody->definition.initialVelocity = {v.x, v.y, v.z};
                } else if (key == "particles") {
                    ParticleComponent particles;
                    particles.maxParticles =
                        static_cast<std::uint32_t>(std::max(reader.number(), 0.0f));
                    particles.emissionRate = reader.number();
                    particles.lifetime = reader.number();
                    entity.particles = particles;
                } else if (key == "particleShape" && entity.particles) {
                    const std::string shape = reader.next();
                    entity.particles->shape = shape == "cone" ? EmitterShape::Cone
                                              : shape == "box" ? EmitterShape::Box
                                                               : EmitterShape::Point;
                } else if (key == "particleConeAngle" && entity.particles)
                    entity.particles->coneAngleDegrees = reader.number();
                else if (key == "particleBoxExtents" && entity.particles)
                    entity.particles->boxExtents = reader.vec3();
                else if (key == "particleDirection" && entity.particles)
                    entity.particles->direction = reader.vec3();
                else if (key == "particleSpeed" && entity.particles)
                    entity.particles->speed = reader.number();
                else if (key == "particleSpeedJitter" && entity.particles)
                    entity.particles->speedJitter = reader.number();
                else if (key == "particleLifetimeJitter" && entity.particles)
                    entity.particles->lifetimeJitter = reader.number();
                else if (key == "particleGravity" && entity.particles)
                    entity.particles->gravity = reader.vec3();
                else if (key == "particleDrag" && entity.particles)
                    entity.particles->drag = reader.number();
                else if (key == "particleAttractor" && entity.particles) {
                    entity.particles->attractorOffset = reader.vec3();
                    entity.particles->attractorStrength = reader.number();
                } else if (key == "particleRepulsor" && entity.particles) {
                    entity.particles->repulsorOffset = reader.vec3();
                    entity.particles->repulsorStrength = reader.number();
                } else if (key == "particlePlane" && entity.particles) {
                    entity.particles->collidePlane = reader.number() != 0.0f;
                    entity.particles->planeHeight = reader.number();
                } else if (key == "particleRestitution" && entity.particles)
                    entity.particles->restitution = reader.number();
                else if (key == "particleBounceFriction" && entity.particles)
                    entity.particles->bounceFriction = reader.number();
                else if (key == "particleSphere" && entity.particles) {
                    entity.particles->sphereOffset = reader.vec3();
                    entity.particles->sphereRadius = reader.number();
                } else if (key == "particleSize" && entity.particles) {
                    entity.particles->startSize = reader.number();
                    entity.particles->endSize = reader.number();
                } else if (key == "particleStartColor" && entity.particles) {
                    const glm::vec3 rgb = reader.vec3();
                    entity.particles->startColor = {rgb, reader.number()};
                } else if (key == "particleEndColor" && entity.particles) {
                    const glm::vec3 rgb = reader.vec3();
                    entity.particles->endColor = {rgb, reader.number()};
                } else if (key == "particleBlend" && entity.particles) {
                    entity.particles->blendMode = reader.next() == "alpha"
                                                      ? ParticleBlendMode::Alpha
                                                      : ParticleBlendMode::Additive;
                } else if (key == "particleLooping" && entity.particles)
                    entity.particles->looping = reader.number() != 0.0f;
                else if (key == "particleWorldSpace" && entity.particles)
                    entity.particles->worldSpace = reader.number() != 0.0f;
                else if (key == "particleSeed" && entity.particles)
                    entity.particles->seed =
                        static_cast<std::uint32_t>(std::max(reader.number(), 0.0f));
                else if (key == "particleCullingRadius" && entity.particles)
                    entity.particles->cullingRadius = reader.number();
                else if (key == "instancing") {
                    InstancingComponent instancing;
                    instancing.columns = static_cast<int>(reader.number());
                    instancing.rows = static_cast<int>(reader.number());
                    instancing.layers = static_cast<int>(reader.number());
                    entity.instancing = instancing;
                } else if (key == "instancingSpacing" && entity.instancing)
                    entity.instancing->spacing = reader.number();
                else if (key == "instancingJitter" && entity.instancing)
                    entity.instancing->jitter = reader.number();
                else if (key == "instancingScale" && entity.instancing) {
                    entity.instancing->scaleMin = reader.number();
                    entity.instancing->scaleMax = reader.number();
                } else if (key == "instancingRotationJitter" && entity.instancing)
                    entity.instancing->rotationJitterDegrees = reader.number();
                else if (key == "instancingColorA" && entity.instancing) {
                    const glm::vec3 rgb = reader.vec3();
                    entity.instancing->colorA = {rgb, reader.number()};
                } else if (key == "instancingColorB" && entity.instancing) {
                    const glm::vec3 rgb = reader.vec3();
                    entity.instancing->colorB = {rgb, reader.number()};
                } else if (key == "instancingSeed" && entity.instancing)
                    entity.instancing->seed =
                        static_cast<std::uint32_t>(std::max(reader.number(), 0.0f));
                else if (key == "instancingCastShadow" && entity.instancing)
                    entity.instancing->castShadow = reader.number() != 0.0f;
                else if (key == "nbody") {
                    NBodyComponent nbody;
                    nbody.bodyCount =
                        static_cast<std::uint32_t>(std::max(reader.number(), 0.0f));
                    nbody.gravitationalConstant = reader.number();
                    entity.nbody = nbody;
                } else if (key == "nbodySoftening" && entity.nbody)
                    entity.nbody->softening = reader.number();
                else if (key == "nbodyDisc" && entity.nbody) {
                    entity.nbody->discRadius = reader.number();
                    entity.nbody->discThickness = reader.number();
                } else if (key == "nbodyCentralMass" && entity.nbody)
                    entity.nbody->centralMass = reader.number();
                else if (key == "nbodyBodyMass" && entity.nbody)
                    entity.nbody->bodyMass = reader.number();
                else if (key == "nbodyTimeScale" && entity.nbody)
                    entity.nbody->timeScale = reader.number();
                else if (key == "nbodySubsteps" && entity.nbody)
                    entity.nbody->substeps = static_cast<int>(reader.number());
                else if (key == "nbodySize" && entity.nbody)
                    entity.nbody->particleSize = reader.number();
                else if (key == "nbodyInnerColor" && entity.nbody) {
                    const glm::vec3 rgb = reader.vec3();
                    entity.nbody->innerColor = {rgb, reader.number()};
                } else if (key == "nbodyOuterColor" && entity.nbody) {
                    const glm::vec3 rgb = reader.vec3();
                    entity.nbody->outerColor = {rgb, reader.number()};
                } else if (key == "nbodySeed" && entity.nbody)
                    entity.nbody->seed =
                        static_cast<std::uint32_t>(std::max(reader.number(), 0.0f));
                else {
                    log::warn("scene line {}: ignoring unknown key '{}'", lineNumber, key);
                    break; // cannot know how many values it takes; stop this line
                }
            }
            // Cloth/soft preview meshes are regenerated from the
            // component (the serializer writes no mesh name for them).
            if (entity.cloth && !entity.mesh)
                entity.mesh = physics::makeClothPreviewMesh(*entity.cloth);
            else if (entity.softBody && !entity.mesh)
                entity.mesh = physics::makeSoftBodyPreviewMesh(*entity.softBody);
            if (haveModel && !modelResolved) {
                // Incomplete reference (hand-edited file, or an unknown key
                // stopped the line early): keep what was read so re-saving
                // preserves it, but nothing can be re-imported from it.
                log::warn("scene line {}: incomplete model reference for '{}' (expected "
                          "model \"<path>\" node <n> primitive <p>); reference kept, "
                          "no mesh restored",
                          lineNumber, name);
                entity.modelSource = pendingModel;
                entity.modelNode = haveNode ? pendingNode : -1;
                entity.modelPrimitive = havePrimitive ? pendingPrimitive : -1;
            } else if (!haveModel && (haveNode || havePrimitive)) {
                log::warn("scene line {}: node/primitive keys without a model key on '{}'; "
                          "ignoring them",
                          lineNumber, name);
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
