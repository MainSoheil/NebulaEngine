# 7. Scene Management

A `Scene` owns `Entity` structs: name, parent id, `Transform`, optional mesh,
`Material`, optional `Light`, visibility and editor-only flags. This is a
deliberate non-ECS: at Nebula's scale plain structs are easier to read, debug
and serialize; a component system can grow out of it when a real need appears.

```cpp
Scene scene;
Entity& parent = scene.createPrimitive("Cube", {0, 0.5f, 0});
Entity& child  = scene.createPrimitive("Sphere", {0, 1.2f, 0});
scene.setParent(child.id, parent.id);        // cycles are rejected
glm::mat4 world = scene.worldMatrix(child.id);
scene.destroy(parent.id);                    // destroys the subtree
```

`scene.buildFrame(frame, aspect, editorMode, selectedId)` resolves world
matrices, converts light entities to world-space `Light`s (direction follows
entity rotation, so rotating a light aims it), and fills `FrameData`.

## Scene files

`.nebula` files are plain text, one statement per line, diff-friendly:

```
nebula-scene 1
scene "Demo"
camera position 0 2 8 yaw 0 pitch -10 fov 60
entity "Cube" mesh Cube position 0 0.5 0 rotation 0 30 0 albedo 1 0 0 1 roughness 0.4
entity "Sun" light directional intensity 2.5 direction -0.4 -1 -0.3
entity "Child" parent "Cube" mesh Sphere position 0 1.2 0
```

`serializeScene` / `deserializeScene` / `saveScene` / `loadScene` in
`SceneSerializer.hpp`. Unknown keys warn and are skipped, so newer files load
in older builds. The sandbox loads one with `--scene path.nebula`.
