#pragma once

#include "nebula/scene/Scene.hpp"

#include <string>

namespace nebula {

// Scene files (.nebula) are plain text, one statement per line, so they diff
// well in git and can be edited by hand:
//
//   nebula-scene 1
//   scene "Demo"
//   environment sky 1 zenith 0.08 0.18 0.42 horizon 0.62 0.72 0.86
//               ground 0.16 0.13 0.1 skyIntensity 1 ambientIntensity 1
//   post toneMapping aces exposure 1
//   camera position 0 2 8 yaw 0 pitch -10 fov 60
//   entity "Cube" mesh Cube position 0 0.5 0 rotation 0 30 0 scale 1 1 1
//   entity "Sun" light directional color 1 0.95 0.85 intensity 2.5 direction -0.4 -1 -0.3
//                castShadow 1 shadowMapSize 2048 shadowExtent 0 shadowBias 0.0005
//                shadowNormalBias 0.02 shadowFilterRadius 1
//   entity "Child" parent "Cube" mesh Sphere position 0 1.2 0
//   entity "Leaf" parent "Tree" model "assets/models/tree.glb" node 3 primitive 0
//                position 0 1 0 ... alphaMode mask alphaCutoff 0.5 doubleSided 1
//
// Materials: albedo r g b a, roughness r, metallic m, emissive r g b intensity,
// alphaMode opaque|mask|blend, alphaCutoff c, doubleSided 0|1.
// environment/post/shadow keys are optional on load: files written before
// M5 (without them) load with the EnvironmentSettings/PostSettings/Light
// defaults. toneMapping is one of none|reinhard|aces; shadowExtent 0 means
// auto-fit the scene bounds.
// Unknown keys are ignored with a warning, so newer files still load in older
// builds (an older build stops parsing that entity line at the first key it
// does not know, so it keeps the entity and any keys before that point).
// Custom (non-primitive) meshes are referenced by name and must be
// re-registered by the application after loading.
//
// Imported models (M6) are referenced, not embedded: an entity that came
// from importModel() writes `model "<path>" node <n> primitive <p>` instead
// of a mesh name, early in its line. On load the model file is re-imported
// (once per distinct path) and the matching primitive's mesh and material
// are copied onto the entity; the transform/material keys that follow in
// the line then apply as overrides, so in hand-written files the model
// keys must come before any material overrides. Node and root entities
// (primitive -1) restore no geometry -- their hierarchy and transforms come
// from the scene file itself, entity by entity. Limits of the reference
// approach: edits to imported mesh vertices are not saved (the geometry
// always comes from the model file), material overrides are saved (for
// model entities the serializer writes material scalar fields explicitly, even
// ones back at their defaults, so overriding an imported value sticks;
// a map override needs a texture source, and clearing an imported map
// cannot be expressed), and if the model file is missing or unreadable the
// load warns and keeps the entity with its transform and material
// overrides but no mesh, preserving the model reference so re-saving does
// not lose it.
std::string serializeScene(const Scene& scene);
// Throws std::runtime_error with the line number on malformed input.
Scene deserializeScene(const std::string& text);
bool saveScene(const Scene& scene, const std::string& path);
Scene loadScene(const std::string& path);

} // namespace nebula
