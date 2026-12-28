#pragma once

#include "nebula/scene/Scene.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace nebula {

// Result of importModel(): where the model landed plus what was built.
// Counts are of things actually created: entitiesCreated includes the root
// wrapper, meshes counts imported primitives, materials counts distinct
// glTF materials converted, textures counts TextureData created (an image
// shared by several maps, or unpacked into roughness+metallic, counts once
// per TextureData). warnings lists everything that was skipped or
// approximated; each warning is also sent to log::warn.
struct ImportReport {
    std::string path;
    EntityId root = kNoEntity;
    std::size_t entitiesCreated = 0;
    std::size_t meshes = 0;
    std::size_t materials = 0;
    std::size_t textures = 0;
    std::vector<std::string> warnings;
};

// Import a glTF 2.0 model (.gltf or .glb) into `scene` under `parent`
// (kNoEntity = scene root) and return a report.
//
// Structure: a root wrapper entity named after the file stem holds the
// model's default scene; every glTF node becomes an entity with its local
// transform, and a node with a mesh gets one child entity per primitive
// carrying the mesh and material. Imported entities record modelSource /
// modelNode / modelPrimitive (see Entity) so scene files can re-import the
// model instead of embedding its geometry.
//
// Supported: node hierarchy, TRS and matrix transforms, triangle
// primitives (indexed or not), POSITION/NORMAL/TEXCOORD_0/COLOR_0,
// pbrMetallicRoughness materials with base-colour, metallic-roughness
// (unpacked), normal, occlusion and emissive maps, alpha modes,
// double-sided, KHR_materials_emissive_strength, external/data-URI/GLB
// buffers and images. Animation, skins, morph targets, cameras and lights
// are not imported (warned about; transforms and base meshes still are).
//
// The import is atomic-ish: the file is fully parsed and every mesh,
// material and texture built before any entity is created, so a failure
// leaves the scene untouched. Throws std::runtime_error with a useful
// message on an unsupported extension, a malformed file, a missing
// external buffer, or an unsupported required extension. Recoverable
// problems (missing texture file, unsupported primitive mode, ...) become
// warnings in the report instead.
ImportReport importModel(Scene& scene, const std::string& path,
                         EntityId parent = kNoEntity);

} // namespace nebula
