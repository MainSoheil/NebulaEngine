#version 450
// Nebula mesh fragment shader: a compact physically based lighting model
// (GGX specular + Lambert diffuse, the same family as glTF's PBR) with up to
// 8 directional/point/spot lights, shadow maps with PCF (1 directional,
// up to 4 spot, up to 2 point cube maps; M10), and
// image-based ambient from the analytic sky (M5). Alpha-mask discard and
// double-sided back-face normal flipping arrived with model import (M6).
// Everything is linear HDR; the tone-mapping pass (tonemap.frag) forms the
// final display image.

layout(location = 0) in vec3 inWorldPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColor;
layout(location = 3) in vec2 inUv;

// Must match FrameUniform in RendererImpl.hpp exactly (std140, every
// member 16-byte aligned); the same block is declared in every shader.
layout(set = 0, binding = 0) uniform Frame {
    mat4 view;
    mat4 projection;
    mat4 invViewProjection;
    mat4 shadowViewProjection;
    vec4 cameraPosition; // xyz = world position
    vec4 ambient;        // rgb = flat ambient colour
    vec4 fog;            // rgb = fog colour, w = density (0 = off)
    ivec4 lightCount;    // x = lights, y = shadow light index (-1 = none),
                         // z = sky enabled, w = tone mapping mode
    // Each light: position/type, direction/range, colour/intensity, spot cosines.
    vec4 lightData[32];
    vec4 skyZenith;      // rgb = zenith colour, w = sky intensity
    vec4 skyHorizon;     // rgb = horizon colour, w = ambient intensity
    vec4 skyGround;      // rgb = ground colour
    vec4 shadowParams;   // x = depth bias, y = normal bias (m),
                         // z = PCF radius (texels), w = 1 / shadow map size
    vec4 sunDirection;   // xyz = direction TO the sun, w = 1 if a sun exists
    vec4 sunColor;       // rgb = sun colour, w = sun intensity
    vec4 skySh[4];       // L0+L1 SH of sky radiance (rgb per coeff)
    vec4 postParams;     // x = exposure, y = output is sRGB-encoded by HW
    mat4 spotShadowViewProjection[4]; // per spot shadow slot (M10)
    vec4 spotShadowParams[4];  // x bias, y normal bias, z PCF radius, w 1/size
    vec4 pointShadowParams[2]; // same, per point cube slot
    vec4 pointShadowRange[2];  // x near, y far (metres) per point slot
    ivec4 shadowSlots[2];      // shadow code per light (renderMath::assignShadowSlots)
    vec4 bloomParams;          // x threshold, y soft knee, z intensity, w enabled
} frame;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 albedo;
    vec4 emissive;
    // x = roughness, y = metallic, z = flags bitfield (1 = unlit,
    // 2 = selected, 4 = alpha-mask), w = alpha cutoff for mask mode.
    // Must match PushConstants in RendererImpl.hpp.
    vec4 params;
    vec4 uvParams; // xy = uv scale, z = normal scale, w = AO strength
} push;

// Material maps (set 1). The renderer always binds all six; unassigned maps
// are neutral fallbacks (white / flat normal / black), so no branching here.
// Base colour and emissive are sRGB images: the GPU decodes them to linear
// while sampling. The data maps are linear images, sampled as stored.
layout(set = 1, binding = 0) uniform sampler2D baseColorMap;
layout(set = 1, binding = 1) uniform sampler2D normalMap;
layout(set = 1, binding = 2) uniform sampler2D roughnessMap;
layout(set = 1, binding = 3) uniform sampler2D metallicMap;
layout(set = 1, binding = 4) uniform sampler2D aoMap;
layout(set = 1, binding = 5) uniform sampler2D emissiveMap;

// Directional shadow map (set 0, binding 1): a depth image sampled as a
// plain texture (manual PCF below, not a comparison sampler, so the filter
// radius is ours to control). Clamp-to-border with a white border means
// fragments outside the shadow camera read depth 1.0 = lit. Always bound,
// even with no shadow-casting light; lightCount.y then stays -1.
layout(set = 0, binding = 1) uniform sampler2D shadowMap;
// Spot shadow maps (bindings 3-6) and point cube shadow maps (7-8),
// one binding per slot: indexing a sampler array with a per-light slot
// would need the dynamic-indexing feature, while separate bindings
// work everywhere and the slot count is small and fixed. Always bound
// (fallbacks when a slot is unused); frame.shadowSlots says which
// lights actually sample which map.
layout(set = 0, binding = 3) uniform sampler2D spotShadowMap0;
layout(set = 0, binding = 4) uniform sampler2D spotShadowMap1;
layout(set = 0, binding = 5) uniform sampler2D spotShadowMap2;
layout(set = 0, binding = 6) uniform sampler2D spotShadowMap3;
layout(set = 0, binding = 7) uniform samplerCube pointShadowMap0;
layout(set = 0, binding = 8) uniform samplerCube pointShadowMap1;

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

// GGX/Trowbridge-Reitz normal distribution: how many microfacets face halfway
// between light and view. Roughness widens the highlight.
float distributionGGX(vec3 n, vec3 h, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndh = max(dot(n, h), 0.0);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// Schlick-GGX geometry term: microfacets shadowing each other.
float geometrySchlick(float ndv, float roughness) {
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    return ndv / (ndv * (1.0 - k) + k);
}

// Fresnel-Schlick: surfaces reflect more at grazing angles. Metals tint the
// reflection with their albedo (f0), dielectrics reflect a neutral 4%.
vec3 fresnelSchlick(float cosTheta, vec3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Tangent frame from screen-space derivatives (the "cotangent frame"
// method): no per-vertex tangents needed, works on any mesh with UVs.
// Nebula UVs have v=1 at the top and normal maps are +Y-up, which is what
// the sign conventions below assume.
mat3 tangentFrame(vec3 normal, vec3 position, vec2 uv) {
    vec3 dpdx = dFdx(position);
    vec3 dpdy = dFdy(position);
    vec2 duvdx = dFdx(uv);
    vec2 duvdy = dFdy(uv);
    vec3 dpdyPerp = cross(normal, dpdy);
    vec3 dpdxPerp = cross(dpdx, normal);
    vec3 tangent = dpdyPerp * duvdx.x + dpdxPerp * duvdy.x;
    vec3 bitangent = dpdyPerp * duvdx.y + dpdxPerp * duvdy.y;
    float invMax = inversesqrt(max(dot(tangent, tangent), dot(bitangent, bitangent)));
    return mat3(tangent * invMax, bitangent * invMax, normal);
}

// The analytic sky gradient, identical to sky.frag (background) so surfaces
// are lit by the same sky the camera sees. Keep the two in sync.
vec3 skyColor(vec3 direction) {
    float y = clamp(direction.y, -1.0, 1.0);
    vec3 color = y >= 0.0
        ? mix(frame.skyHorizon.rgb, frame.skyZenith.rgb, pow(y, 0.6))
        : mix(frame.skyHorizon.rgb, frame.skyGround.rgb, pow(-y, 0.5));
    return color * frame.skyZenith.w; // sky intensity
}

// Sky ambient irradiance from the L0+L1 spherical harmonics the CPU
// projected from the same gradient (renderMath::computeSkySh /
// evaluateSkyIrradiance; keep the constants in sync). Returns E(n), the
// cosine-weighted integral of sky radiance around the normal, scaled by
// ambientIntensity (skyIntensity is already baked into the coefficients).
// Lambert diffuse is albedo / pi * E, so the caller divides by pi once.
vec3 skyIrradiance(vec3 normal) {
    vec3 irradiance = 0.88622693 * frame.skySh[0].rgb
        + 1.02332671 * (frame.skySh[1].rgb * normal.y
                      + frame.skySh[2].rgb * normal.z
                      + frame.skySh[3].rgb * normal.x);
    return max(irradiance, vec3(0.0)) * frame.skyHorizon.w; // ambient intensity
}

// Shadow factor in [0, 1]: 1 = fully lit. Manual 3x3 PCF: sample the
// depth map at nine points spread by the filter radius and average the
// comparisons, which softens the edge over ~2*radius texels. Biases
// fight shadow acne (a surface shadowing itself through depth
// quantisation): the sample point is first pushed along the surface
// normal (normal bias, metres), then the stored depth must beat the
// fragment depth by the depth bias, scaled up at grazing light angles
// where acne is worst. Outside the shadow camera the fragment is lit.
// params = (depth bias, normal bias, PCF radius texels, 1/map size).
float pcfShadow2D(sampler2D map, mat4 viewProjection, vec4 params,
                  vec3 worldPosition, vec3 normal, float ndl) {
    vec3 offsetPosition = worldPosition + normal * params.y;
    vec4 clip = viewProjection * vec4(offsetPosition, 1.0);
    if (clip.w <= 0.0) return 1.0; // behind a spot light's camera
    vec3 ndc = clip.xyz / clip.w;
    // Negative viewport height in the shadow pass (like the mesh
    // pass): NDC +Y is texture row 0, so v flips
    // (renderMath::clipToShadowUv).
    vec2 uv = vec2(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y);
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))
            || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    float bias = params.x * (2.0 - clamp(ndl, 0.0, 1.0));
    float radius = params.z * params.w; // texels -> uv
    float lit = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float storedDepth = texture(map, uv + vec2(x, y) * radius).r;
            lit += storedDepth < ndc.z - bias ? 0.0 : 1.0;
        }
    }
    return lit / 9.0;
}

float directionalShadowFactor(vec3 worldPosition, vec3 normal, float ndl) {
    return pcfShadow2D(shadowMap, frame.shadowViewProjection,
                       frame.shadowParams, worldPosition, normal, ndl);
}

float spotShadowFactor(int slot, vec3 worldPosition, vec3 normal, float ndl) {
    // Constant-index branches: each arm samples a different binding.
    if (slot == 0) return pcfShadow2D(spotShadowMap0, frame.spotShadowViewProjection[0],
                                      frame.spotShadowParams[0], worldPosition, normal, ndl);
    if (slot == 1) return pcfShadow2D(spotShadowMap1, frame.spotShadowViewProjection[1],
                                      frame.spotShadowParams[1], worldPosition, normal, ndl);
    if (slot == 2) return pcfShadow2D(spotShadowMap2, frame.spotShadowViewProjection[2],
                                      frame.spotShadowParams[2], worldPosition, normal, ndl);
    return pcfShadow2D(spotShadowMap3, frame.spotShadowViewProjection[3],
                       frame.spotShadowParams[3], worldPosition, normal, ndl);
}

// Point-light shadow: sample the cube map along the light->receiver
// direction and compare against the receiver's own perspective depth
// (renderMath::pointShadowDepth). PCF taps offset the direction in the
// tangent plane by ~radius texels (one texel subtends about 2/size
// radians at a face centre); taps that cross a face edge simply sample
// the neighbouring face, which is the cube map's whole point.
float pcfShadowCube(samplerCube map, vec4 params, vec4 range, vec3 lightPosition,
                    vec3 worldPosition, vec3 normal, float ndl) {
    vec3 offsetPosition = worldPosition + normal * params.y;
    vec3 toReceiver = offsetPosition - lightPosition;
    float distance = length(toReceiver);
    if (distance <= range.x || distance >= range.y) return 1.0;
    vec3 direction = toReceiver / distance;
    // Stored cube depth is perspective depth along the face axis
    // (planar view depth), not radial distance: the receiver depth
    // must use the major-axis component, which is exactly the view
    // depth the face camera saw. Using the radial distance here
    // shadows everything except a disc around each face axis.
    float planarDepth = max(max(abs(toReceiver.x), abs(toReceiver.y)),
                            abs(toReceiver.z));
    float receiverDepth = range.y * (planarDepth - range.x)
                        / ((range.y - range.x) * planarDepth);
    float bias = params.x * (2.0 - clamp(ndl, 0.0, 1.0));
    vec3 helper = abs(direction.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(helper, direction));
    vec3 bitangent = cross(direction, tangent);
    float radius = params.z * 2.0 * params.w; // texels -> radians (approx)
    float lit = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            vec3 tap = direction + (tangent * float(x) + bitangent * float(y)) * radius;
            float storedDepth = texture(map, tap).r;
            lit += storedDepth < receiverDepth - bias ? 0.0 : 1.0;
        }
    }
    return lit / 9.0;
}

float pointShadowFactor(int slot, vec3 lightPosition, vec3 worldPosition,
                        vec3 normal, float ndl) {
    if (slot == 0) return pcfShadowCube(pointShadowMap0, frame.pointShadowParams[0],
                                        frame.pointShadowRange[0], lightPosition,
                                        worldPosition, normal, ndl);
    return pcfShadowCube(pointShadowMap1, frame.pointShadowParams[1],
                         frame.pointShadowRange[1], lightPosition,
                         worldPosition, normal, ndl);
}

void main() {
    vec2 uv = inUv * push.uvParams.xy;
    vec4 base = push.albedo * inColor * texture(baseColorMap, uv);
    // Material flags packed into params.z (see PushConstants): bit0 unlit,
    // bit1 selected, bit2 alpha-mask. params.w is the mask cutoff.
    int flags = int(push.params.z + 0.5);
    bool unlit = (flags & 1) != 0;
    bool selected = (flags & 2) != 0;
    bool alphaMask = (flags & 4) != 0;
    // Alpha test (glTF MASK): cut-out surfaces such as foliage. Discarding
    // keeps depth writing and needs no sorting, unlike blending. Runs
    // before the unlit return so mask + unlit still cuts out.
    if (alphaMask && base.a < push.params.w) discard;
    vec3 emissive = push.emissive.rgb * push.emissive.w * texture(emissiveMap, uv).rgb;
    if (unlit) { // editor helpers, debug drawing
        outColor = vec4(base.rgb + emissive, base.a);
        return;
    }

    vec3 geometricNormal = normalize(inNormal);
    // Double-sided materials rasterise back faces too (cull-none pipeline);
    // their interpolated normal still points away from the viewer, so flip
    // it or the back side would light as if facing away. Single-sided
    // pipelines cull back faces, so this only fires where it should.
    if (!gl_FrontFacing) geometricNormal = -geometricNormal;
    vec3 tangentNormal = texture(normalMap, uv).xyz * 2.0 - 1.0;
    tangentNormal.xy *= push.uvParams.z; // normal scale
    vec3 n = normalize(tangentFrame(geometricNormal, inWorldPosition, uv) * tangentNormal);
    vec3 v = normalize(frame.cameraPosition.xyz - inWorldPosition);
    float roughness = clamp(push.params.x * texture(roughnessMap, uv).r, 0.04, 1.0);
    float metallic = clamp(push.params.y * texture(metallicMap, uv).r, 0.0, 1.0);
    float ao = mix(1.0, texture(aoMap, uv).r, push.uvParams.w);
    vec3 f0 = mix(vec3(0.04), base.rgb, metallic);

    // Ambient: the flat ambientLight term (kept for compatibility) plus
    // sky-derived image-based ambient. ambientIntensity scales only the
    // sky term; skyEnabled gates only the background, not this lighting,
    // so a scene can hide the sky and still be lit by it. Metals have no
    // diffuse response, hence (1 - metallic) on the diffuse ambient.
    vec3 result = frame.ambient.rgb * base.rgb * ao
                + base.rgb / PI * skyIrradiance(n) * (1.0 - metallic) * ao;

    // Environment specular: reflect the view ray into the analytic sky.
    // Roughness blurs the gradient toward the horizon average (a poor
    // man's prefiltered mip chain) and dims it; Fresnel decides how much
    // is reflected. This is what makes the metal sphere read as metal
    // even where no light's highlight lands.
    {
        vec3 reflection = reflect(-v, n);
        vec3 envColor = mix(skyColor(reflection),
                            frame.skyHorizon.rgb * frame.skyZenith.w,
                            roughness * roughness * 0.85);
        vec3 envFresnel = fresnelSchlick(max(dot(n, v), 0.0), f0);
        result += envColor * envFresnel * (1.0 - roughness * 0.6)
                * frame.skyHorizon.w * ao; // ambient intensity
    }

    for (int i = 0; i < frame.lightCount.x; ++i) {
        vec4 positionType = frame.lightData[i * 4 + 0]; // xyz position, w type
        vec4 directionRange = frame.lightData[i * 4 + 1];
        vec4 colorIntensity = frame.lightData[i * 4 + 2];
        vec4 spot = frame.lightData[i * 4 + 3]; // x = cos(inner), y = cos(outer)

        vec3 l;
        float attenuation = 1.0;
        if (positionType.w < 0.5) { // directional: direction only, no falloff
            l = normalize(-directionRange.xyz);
        } else {
            vec3 toLight = positionType.xyz - inWorldPosition;
            float distance = length(toLight);
            l = toLight / max(distance, 1e-4);
            float range = max(directionRange.w, 0.01);
            // Smooth window that reaches exactly zero at range, over the
            // physical inverse-square falloff.
            float window = clamp(1.0 - pow(distance / range, 4.0), 0.0, 1.0);
            attenuation = window * window / max(distance * distance, 0.01);
            if (positionType.w > 1.5) { // spot cone
                float cosAngle = dot(normalize(directionRange.xyz), -l);
                attenuation *= smoothstep(spot.y, spot.x, cosAngle);
            }
        }

        vec3 radiance = colorIntensity.rgb * colorIntensity.w * attenuation;
        // Shadow slot code for this light (renderMath::assignShadowSlots):
        // 0 unshadowed, 1 directional, 2-5 spot slots, 6-7 point slots.
        int shadowCode = frame.shadowSlots[i >> 2][i & 3];
        if (shadowCode == 1) {
            radiance *= directionalShadowFactor(inWorldPosition, n,
                                                max(dot(n, l), 0.0));
        } else if (shadowCode >= 2 && shadowCode <= 5) {
            radiance *= spotShadowFactor(shadowCode - 2, inWorldPosition, n,
                                         max(dot(n, l), 0.0));
        } else if (shadowCode >= 6) {
            radiance *= pointShadowFactor(shadowCode - 6, positionType.xyz,
                                          inWorldPosition, n,
                                          max(dot(n, l), 0.0));
        }
        vec3 h = normalize(v + l);
        float ndl = max(dot(n, l), 0.0);
        float ndv = max(dot(n, v), 0.0);

        float d = distributionGGX(n, h, roughness);
        float g = geometrySchlick(ndv, roughness) * geometrySchlick(ndl, roughness);
        vec3 f = fresnelSchlick(max(dot(h, v), 0.0), f0);
        vec3 specular = d * g * f / max(4.0 * ndv * ndl, 1e-4);

        // Energy conservation: what specular reflects, diffuse cannot.
        vec3 diffuseWeight = (vec3(1.0) - f) * (1.0 - metallic);
        result += (diffuseWeight * base.rgb / PI + specular) * radiance * ndl;
    }

    result += emissive;
    if (selected) result += vec3(0.08, 0.06, 0.0); // selection tint

    // Exponential fog by distance from the camera.
    if (frame.fog.w > 0.0) {
        float distance = length(frame.cameraPosition.xyz - inWorldPosition);
        float factor = 1.0 - exp(-frame.fog.w * frame.fog.w * distance * distance);
        result = mix(result, frame.fog.rgb, clamp(factor, 0.0, 1.0));
    }

    outColor = vec4(result, base.a);
}
