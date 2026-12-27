# 5. Working with 3D Objects

## Coordinates

Right-handed world: **+X right, +Y up, -Z forward**, 1 unit = 1 metre.
Colours are linear RGB; the sRGB swapchain encodes them for display. The
single Y-flip between world and Vulkan framebuffer happens in the renderer's
viewport (negative height) — never in matrices or shaders.

## Vectors, matrices, transforms

A `Transform` is position + quaternion rotation + scale. Its matrix is
`T * R * S`: a point is scaled in local space, then rotated, then translated.
Quaternions avoid gimbal lock and interpolate cleanly; euler degrees exist
only as an editor convenience (`setEulerDegrees` / `eulerDegrees`, applied
yaw-then-pitch-then-roll).

Spaces you will meet: **local** (mesh vertices around their origin), **world**
(after the entity and its parents), **view** (camera at origin looking -Z;
the view matrix is the inverse camera transform), **clip** (after projection;
Vulkan depth in [0, 1], which `GLM_FORCE_DEPTH_ZERO_TO_ONE` arranges).

## Cameras

`Camera` = transform + projection (perspective FOV/near/far, or orthographic
height). `lookAt`, `rotate(yaw, pitch)` (pitch clamped), and `moveLocal`
(x right, y up, z backward) cover fly cameras. Multiple cameras are just
multiple `Camera` values; assign the active one to `scene.camera`.

## Meshes

`MeshData` is CPU geometry: `Vertex{position, normal, color, uv}` plus
optional 32-bit indices and a topology (triangles or lines). Built-ins:
`makePlane/Cube/Sphere/Cylinder/Cone/Grid/Axes`, or `makePrimitive("Cube")`
by name. Custom geometry is the same struct filled by hand;
`computeNormals()` derives smooth normals, `bounds()` gives the AABB used for
culling and picking. After editing vertices in place, call `touch()` so the
renderer re-uploads. The renderer caches GPU buffers per mesh id.
