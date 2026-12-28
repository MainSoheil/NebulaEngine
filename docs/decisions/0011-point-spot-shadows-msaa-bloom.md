# ADR 0011: Spot/point shadows, MSAA and bloom (M10 polish)

## Decision
The M10 polish milestone closes the rendering gaps ADR 0006 deferred:
spot and point shadow maps, MSAA on the HDR target, and bloom. SSAO was
evaluated and stays deferred (below). Everything stays behind the
existing FrameData contract; no new dependencies, no Vulkan types in
public headers, and the shadow/post maths that can be pure CPU code
lives in `nebula/renderer/RenderMath.hpp` with unit tests.

### Shadow-casting lights: caps and selection policy
Per frame the renderer shadows at most **1 directional + 4 spot + 2
point** lights (`kMaxDirectionalShadowLights` / `kMaxSpotShadowLights`
/ `kMaxPointShadowLights` in `Light.hpp`). When more lights of a type
have `castShadow` set, the **first ones in scene (FrameData) order win
the slots**; later casters are lit but unshadowed and the renderer
warns once with the dropped count. First-in-order was chosen over
intensity/distance ranking because it is deterministic and stable:
animating a light's intensity never pops a shadow on or off, and the
author controls priority by reordering lights or clearing `castShadow`
on a brighter-but-less-important light. The editor inspector states
the caps in the Cast Shadow tooltip; the profiler reports how many
shadow lights of each type actually rendered.

Each slot owns its map (no atlas): one 2D map for the directional
light, one 2D map per spot slot, one cube map per point slot, sized by
each light's `shadowMapSize` (clamped 128..min(8192, device limit),
recreated only when the winning light asks for a different size).
Descriptor set 0 grew one binding per slot (3-6 spot, 7-8 point)
instead of sampler arrays, so no dynamic-indexing feature is required;
every binding is always written, with white fallbacks when a slot is
inactive or shadows are unavailable. The shadow camera travels in push
constants (`{model, shadowViewProjection}`, exactly 128 bytes), so one
depth-only pipeline pair (regular + instanced casters) serves
directional, spot and all six cube faces. Instanced fields cast into
every shadow pass as one draw each. Alpha-mask casters still render
solid and transparent/unlit items never cast (unchanged from M5).

### Spot shadows
A perspective depth map from the light's position along its direction,
field of view = twice the outer cone angle, near/far derived from
`range` (`fitSpotShadowCamera`). The outer angle is clamped to 85
degrees for the shadow camera: past that the perspective map wastes
most texels at the rim. The light still illuminates its full authored
cone; only shadow coverage stops at 85 degrees. Sampling reuses the
directional PCF (3x3 taps, filter radius in texels, depth + normal
bias), so `shadowMapSize` / `shadowBias` / `shadowNormalBias` /
`shadowFilterRadius` — serialized since v0.5 — now take effect for
spot and point lights exactly as they already did for directional.
`shadowExtent` remains directional-only; the inspector says so.

### Point shadows: cube maps, not dual-paraboloid
Point lights render a **six-face cube depth map** (90-degree faces in
Vulkan layer order +X, -X, +Y, -Y, +Z, -Z) and the mesh shader samples
it with `samplerCube`, PCF taps offset in the tangent plane. The
alternative, dual-paraboloid mapping, needs two passes anyway, plus a
custom depth encoding, vertex warping to avoid clipping artefacts at
the paraboloid rim, and manual face selection in the shader — and it
distorts texel density toward the rim. The cube map reuses the
ordinary depth pipeline six times and lets hardware face selection and
seam filtering do the work; its cost (6x caster draws per point light)
is bounded by the 2-light cap and visible in the profiler's shadow
draw/triangle counts.

Two cube-specific correctness details, both found by rendering test
scenes on lavapipe rather than by reasoning alone:

- **Receiver depth is planar, not radial.** The cube map stores
  perspective depth along each face axis. Comparing it against the
  receiver's radial distance shadows everything except a disc around
  each face axis. The shader therefore feeds the major-axis component
  of the light-to-receiver vector into the same depth formula
  (`renderMath::pointShadowDepth` documents this).
- **Cube faces render with a positive-height viewport.** Vulkan's
  `samplerCube` face orientation is mirrored in Y against Nebula's
  negative-viewport mesh convention, so faces rendered the mesh-pass
  way sample back vertically flipped. Cube passes flip the viewport
  height sign and use clockwise-front-face pipeline variants (winding
  flips with the viewport); `pointShadowFaceUp` gives the matching up
  hints. Directional/spot maps keep the negative viewport.

### MSAA
`PostSettings::msaaSamples` (1/2/4/8, default 4) multisamples the HDR
scene pass: per-frame-slot multisampled colour+depth targets, resolved
by dynamic rendering (average) into the HDR target before bloom and
tone mapping. The requested count is clamped to what the GPU supports
— framebuffer colour/depth sample-count limits intersected with the
scene-colour and depth formats' sample counts, queried, never assumed
(`renderMath::clampMsaaSamples`; lavapipe offers 1x/4x, so 2x/8x clamp
down there). `RenderStats::msaaSamples` and the profiler report the
count actually used. Changing the count rebuilds the scene pipelines
after `waitIdle`, because in-flight pipelines must not be destroyed —
a brief hitch, like a resize. The editor viewport records through the
same `recordScene()` path, so MSAA (and bloom) apply there too.
Alpha-to-coverage is not used; alpha-mask edges still alias.

### Bloom
`PostSettings` gains `bloomEnabled` (default on), `bloomThreshold`,
`bloomSoftKnee`, `bloomIntensity`, `bloomRadius`. The chain is a
half-resolution bright pass + separable 9-tap Gaussian blur (H then V,
ping-pong targets per frame slot), composited in the tone-map pass
after exposure and before the tone curve. The bright pass applies
exposure before thresholding, so the threshold is in post-exposure
units and raising exposure blooms more — the behaviour authors expect
from the exposure slider. A soft knee avoids a hard threshold edge.
It is a single half-res chain, not a multi-mip pyramid: cheaper and
simpler, with a wider-radius look available via `bloomRadius` at some
quality cost. `renderMath::bloomWeight` / `bloomContribution` mirror
the shader maths for CPU tests.

One adjacent fix: the emissive-map fallback is now white instead of
black. Emissive colour x intensity is the light source and the map
only modulates it; with a black fallback every emissive material
without a map — including every `.nebula` scene file — rendered black
instead of glowing.

### Settings, serialization, undo
MSAA/bloom settings live in Scene Settings (Post Processing) with the
same direct-write + undo-transaction pattern as exposure, and
serialize as extra keys appended to the `post` line (`msaa`, `bloom`,
`bloomThreshold`, `bloomSoftKnee`, `bloomIntensity`, `bloomRadius`).
Pre-M10 files load in M10 builds with the new defaults; an older build
reading a new file warns about the unknown keys and keeps its own
defaults for them. `PostSettings::sanitized()` clamps
every field (MSAA rounds down to a power of two in [1, 8]) so a
hand-edited scene file cannot request nonsense. Defaults changed:
scenes that never authored post settings now render MSAA 4x + bloom.

### SSAO: evaluated, deferred
Not implemented. Nebula is a forward renderer: there is no depth or
normal G-buffer to sample. Clean SSAO would need a depth pre-pass or
HDR-depth copy, view-space normal reconstruction (or a normal target),
a hemisphere kernel pass and a blur — several new targets, passes and
barrier chains, plus tuning to avoid halos on the analytic-sky ambient
it would modulate. That is a milestone of its own; bolting it onto the
polish phase risked the validation-clean state the phase exists to
protect. Revisit if a depth pre-pass lands for other reasons.

## Consequences
- Shadow cost scales with caster count x active shadow passes (up to
  1 + 4 + 12 = 17 depth renders of the caster set in the worst case);
  the profiler aggregates shadow draws/triangles across all passes so
  the cost is visible. No shadow caching or atlas packing yet.
- Point-light PCF radius is an angular approximation (texel angle at
  face centre); softness varies across a face. Acceptable at 512px
  faces with the default 1.5-texel radius.
- Validation: editor, shadow demo and post demo run under the Khronos
  validation layer with synchronization checks at 0 errors/warnings on
  lavapipe (see docs/VALIDATION.md). Windows/MinGW remains unverified,
  as for v0.3-v0.9.
