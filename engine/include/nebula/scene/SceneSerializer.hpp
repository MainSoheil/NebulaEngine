#pragma once

#include "nebula/scene/Scene.hpp"

#include <string>

namespace nebula {

// Scene files (.nebula) are plain text, one statement per line, so they diff
// well in git and can be edited by hand:
//
//   nebula-scene 1
//   scene "Demo"
//   camera position 0 2 8 yaw 0 pitch -10 fov 60
//   entity "Cube" mesh Cube position 0 0.5 0 rotation 0 30 0 scale 1 1 1
//   entity "Sun" light directional color 1 0.95 0.85 intensity 2.5 direction -0.4 -1 -0.3
//   entity "Child" parent "Cube" mesh Sphere position 0 1.2 0
//
// Materials: albedo r g b a, roughness r, metallic m, emissive r g b intensity.
// Unknown keys are ignored with a warning, so newer files still load in older
// builds. Custom (non-primitive) meshes are referenced by name and must be
// re-registered by the application after loading.
std::string serializeScene(const Scene& scene);
// Throws std::runtime_error with the line number on malformed input.
Scene deserializeScene(const std::string& text);
bool saveScene(const Scene& scene, const std::string& path);
Scene loadScene(const std::string& path);

} // namespace nebula
