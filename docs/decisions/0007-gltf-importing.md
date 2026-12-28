# ADR 0007: glTF/GLB model importing with vendored cgltf (M6)

## Decision
M6 adds model importing behind a small asset-layer API
(`nebula/assets/ModelImporter.hpp`: `importModel(scene, path, parent)`
returning an `ImportReport` of counts + warnings). The importer produces
ordinary `MeshData`/`Material`/`Entity` values; the renderer, scene and
editor never see glTF types, and no Vulkan/SDL/ImGui types leak into the
public header.

Parsing uses **cgltf 1.15**, vendored unmodified under
`third_party/cgltf/` (MIT, single header, implementation compiled in
`ModelImporter.cpp` only with warnings suppressed locally, like stb_image
and ImGui). Why cgltf over tinygltf or a hand-written parser:

- One C header, no JSON library dependency (tinygltf pulls in a large
  JSON header); the Windows/MinGW build stays offline and reproducible.
- It parses `.gltf` and `.glb`, resolves external buffers and data URIs,
  and exposes accessors/materials/nodes without owning our data model.
- A hand-written glTF subset would be a JSON parser plus accessor/buffer
  logic to maintain forever, for no learning benefit: the interesting
  engine work is the conversion into Nebula's scene/material model, which
  is ours either way.

## Conversion rules
- Node hierarchy is preserved: one entity per node (TRS, or matrix nodes
  decomposed), one child entity per mesh primitive, under a root wrapper
  named after the file. Import is atomic-ish: everything is parsed and
  built before any entity is created, so a failed import leaves the scene
  untouched. The editor wraps it in undo/redo with rollback on error.
- glTF's packed metallic-roughness texture is unpacked on the CPU into
  Nebula's separate roughness (G channel) and metallic (B channel) maps;
  occlusion reads R. Colour maps are sRGB, data maps linear, decided by
  role. Factors are linear in glTF and pass through unchanged.
- UV v is flipped on import so glTF (0,0) — top-left of the image —
  samples correctly through Nebula's v=1-at-top convention combined with
  stb_image's row flip.
- `alphaMode` maps to `Material::alphaMode` (Opaque/Mask/Blend) with
  `alphaCutoff`; Mask is an alpha test in the mesh fragment shader
  (push-constant flags, still exactly 128 bytes), Blend uses the
  transparent pipeline, and `doubleSided` selects a cull-none opaque
  pipeline with back-face normal flipping. Mask materials cast solid
  shadows (no alpha test in the depth pass yet).
- Unsupported features warn, never crash: animation, skins, morphs,
  cameras, lights, instancing, Draco/meshopt, non-triangle modes,
  TEXCOORD_1+, per-texture sampler state, and texture-transform
  offset/rotation/per-map scales (a uniform scale shared by all maps
  becomes `uvScale`). Unsupported *required* extensions throw, listing
  them. Missing textures warn and leave the scalar material; a missing
  external buffer throws. `KHR_materials_unlit` and
  `KHR_materials_emissive_strength` are supported.

## Scene serialization: reference, don't bake
Imported entities carry `modelSource/modelNode/modelPrimitive`. Scene
files store that reference plus transform and material overrides; loading
re-imports the model (cached per path) and applies the overrides on top.
Baking vertices into the text scene format would bloat it and lose the
link to the source asset. Consequences, documented in
`SceneSerializer.hpp`: vertex edits to imported meshes are not saved,
material overrides are, and a missing model file warns while preserving
the entity and its reference so re-saving keeps it.

## Sample asset without binaries
`assets/models/nebula-sample.gltf` is generated deterministically by
`tools/generate_sample_model.py` (stdlib only): data-URI buffer and PNG
textures, hierarchy, three materials including packed ORM, emissive
strength, and a double-sided Blend prism. Tests construct a `.glb` in
code, so no binary assets enter the repository.
