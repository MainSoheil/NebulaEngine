# 15. Shadows, environment & HDR

Version 0.5 adds three rendering systems. This part explains what each one
does, how it works inside the renderer, and how to control it.

## Directional shadow mapping

A shadow map is a depth image rendered from the light's point of view.
Anything the light cannot "see" (because something closer blocks it) is in
shadow. Nebula's frame now starts with a depth-only pass for the first
directional light whose `castShadow` is true:

1. `renderMath::fitDirectionalShadowCamera` builds an orthographic camera
   looking along the light direction, fitted tightly to the scene bounds
   (or to `Light::shadowExtent` when you set it). It is pure maths in
   `engine/include/nebula/renderer/RenderMath.hpp` and unit-tested: every
   bounds corner must land inside clip space.
2. Casters are drawn with `shadow.vert` (position only, no fragment work)
   into a square depth image, `shadowMapSize` pixels (512-4096).
   Transparent and editor-only items do not cast.
3. The image transitions from depth-attachment to shader-read layout, and
   the mesh fragment shader projects each fragment into light space and
   compares depths. PCF averages several taps (`shadowFilterRadius`, in
   texels) to soften edges.

Two biases fight the classic artefacts: `shadowBias` (depth offset) stops
shadow acne on lit surfaces; `shadowNormalBias` moves the sample point
along the surface normal, which fixes acne at grazing angles with less
peter-panning (shadows detaching from objects). If shadows shimmer or
detach, tune extent first (smaller extent = more texels per metre), then
biases.

Only directional lights cast shadows in 0.5. Point/spot settings exist and
serialize, but are inert; cube shadow maps are a later milestone.

In the editor: select the sun, tick **Cast Shadow** in the inspector, and
adjust map size/extent/biases/filter. The profiler reports shadow draw
calls, triangles and map size. In code:

```cpp
Light sun;
sun.type = LightType::Directional;
sun.direction = glm::normalize(glm::vec3{0.45f, -1.0f, 0.3f});
sun.intensity = 3.2f;
sun.castShadow = true;
sun.shadowMapSize = 2048;
sun.shadowExtent = 10.0f; // 0 = auto-fit scene bounds
scene.createLight("Sun", sun, {0.0f, 8.0f, 0.0f});
```

## Analytic sky and environment lighting

The background sky is a gradient evaluated per pixel from the view
direction: zenith colour overhead, horizon colour at eye level, ground
colour below. No cubemap asset is needed, and the same gradient lights the
scene:

- **Diffuse:** the gradient is integrated on the CPU into L0+L1 spherical
  harmonics (`renderMath::computeSkySh`, 512 deterministic samples). The
  shader evaluates irradiance for the surface normal, so upward faces get
  sky light and downward faces get ground bounce. `ambientIntensity`
  scales this term; the older flat `ambientLight` still adds on top.
- **Specular:** the shader evaluates the gradient in the reflection
  direction, widened by roughness — metals pick up sky colours, as the
  demo's metal sphere shows.

`EnvironmentSettings` lives on the `Scene`, is copied into `FrameData`,
serializes to the scene file, and is editable in the editor's Scene
Settings (nothing selected). `skyEnabled=false` shows the clear colour
instead of the sky but keeps sky ambient; set `ambientIntensity=0` to
remove the ambient too.

## HDR rendering and tone mapping

Before 0.5 the scene rendered straight into the 8-bit sRGB swapchain, so
any light brighter than 1 clipped to white. Now the scene renders into an
RGBA16F HDR target (support is queried; without it the renderer falls
back to an LDR target and logs it), and a fullscreen pass tone-maps it
into the swapchain:

```
linear HDR colour -> exposure multiply -> tone curve -> sRGB encode (hardware)
```

Curves (`PostSettings::toneMapping`, on the scene, editable in the
editor): **ACES** (Narkowicz approximation, filmic roll-off, default),
**Reinhard** (`c/(1+c)`, softer, desaturates highlights), **None**
(clamp, for debugging). Exposure is a plain multiplier before the curve:
doubling exposure is one photographic stop. The CPU mirror of the curves
is `renderMath::toneMap`, unit-tested for monotonicity and saturation.

Try it in the sandbox: `4` cycles the curve, `Shift+Left/Right` changes
exposure, or run `--exposure 3.0` / `--tonemap reinhard` and compare
screenshots. The editor viewport uses the identical path — the tone-mapped
result is what ImGui samples — and the profiler shows HDR on/off plus the
active curve and exposure.

## What is deliberately not here yet

MSAA (multisampled HDR target + resolve), bloom and SSAO were evaluated
and deferred; see ADR 0006 for the reasoning and the shape each will take.
Point/spot shadow maps and HDRI cubemaps are likewise future work behind
the settings that already exist.
