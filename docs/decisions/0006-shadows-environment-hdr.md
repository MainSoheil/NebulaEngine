# ADR 0006: Directional shadows, analytic environment, HDR pipeline (M5)

## Decision
M5 adds three systems behind the existing FrameData contract, with no new
dependencies and no Vulkan/SDL/ImGui types in public headers:

- **Directional shadow mapping.** The first directional light with
  `castShadow` renders a depth-only pass (`shadow.vert`, position only)
  into a square depth image (queried depth format, D32 preferred) sized by
  `Light::shadowMapSize`. The shadow camera is fitted to the scene bounds
  (or `shadowExtent` override) by pure maths in
  `nebula/renderer/RenderMath.hpp`, unit-tested without a GPU. The mesh
  fragment shader samples it with PCF (filter radius in texels), a depth
  bias and a normal bias. Transparent and editor-only items do not cast.
  Point/spot shadow maps are deferred: cube/spot shadow atlases multiply
  the synchronization and descriptor surface, and directional shadows
  cover the sun case that scenes actually use first. Their settings fields
  already serialize, so enabling them later is not a format change.
- **Analytic environment.** The sky is a gradient (zenith/horizon/ground)
  evaluated in `sky.frag` from the view direction — no cubemap asset, no
  binary files in the repo. The same gradient is integrated on the CPU
  into L0+L1 spherical harmonics (`computeSkySh`) for diffuse irradiance,
  and the mesh shader approximates specular environment reflection by
  evaluating the gradient in the reflection direction, blurred by
  roughness. This is image-based lighting from a procedural sky, not from
  a captured HDRI; a cubemap/HDRI path can replace the gradient later
  behind the same `EnvironmentSettings`.
- **HDR + tone mapping.** The scene renders into an RGBA16F target (format
  support queried for colour-attachment + sampled; fallback is an LDR
  target in the final format, logged, with `RenderStats::hdrEnabled`
  false). A fullscreen tone-map pass (ACES Narkowicz fit, Reinhard, or
  none; exposure multiplies before the curve) writes linear values into
  the sRGB swapchain/viewport image, so the hardware performs the sRGB
  encode exactly once. Sandbox and editor share the path:
  shadow pass -> HDR scene pass (sky, then meshes) -> tone-map pass ->
  present / ImGui. One command buffer, layout transitions between passes,
  no per-frame `waitIdle` (target recreation on resize/shadow-size change
  waits once, like the swapchain).

## Evaluated and deferred: MSAA, bloom, SSAO
- **MSAA** is the cleanest next step: a multisampled HDR colour + depth
  pair resolving into the HDR target. It was not added in M5 to keep the
  new synchronization surface (three passes, two layout-tracked targets)
  reviewable in one milestone; the resolve shape is noted in
  `RendererImpl.hpp`. Cost when added: 4x HDR bandwidth, sample-count
  query, pipeline recreation on toggle.
- **Bloom** needs a mip chain of blur targets and a composite step; it
  belongs with a small post-processing chain abstraction rather than as a
  one-off. Deferred to M10+ post-processing.
- **SSAO** needs a depth/normal G-buffer or depth reconstruction plus a
  blur; the current forward renderer has neither. Deferred until a
  post-processing chain exists to host it.

## Consequences
- Push constants remain at the 128-byte limit; shadow/environment data
  travels in the per-frame uniform (set 0 also binds the shadow map and
  HDR target for the tone-map pass).
- Light intensities are now HDR quantities: values above 1 are meaningful
  and tone mapping rolls them off instead of clipping.
- `skyEnabled=false` hides the sky background (clear colour shows) but
  sky ambient still applies; `ambientIntensity=0` removes it. The flat
  `ambientLight` term remains as an additional constant.
