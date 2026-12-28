#version 450
// Analytic gradient sky (M5), drawn first into the HDR target with depth
// test/write off; meshes then paint over it. The gradient function must
// match skyColor() in mesh.frag (which lights surfaces with the same sky)
// and renderMath::skyColor on the CPU. Colours are linear HDR radiance:
// the tone-mapping pass at the end of the frame brings them to display
// range, so values above 1 (the sun disc) are intentional.

layout(location = 0) in vec2 inUv;

// Must match FrameUniform in RendererImpl.hpp (and the copies in the other
// shaders) exactly: std140, every member 16-byte aligned.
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
    vec4 lightData[32];  // per light: position/type, direction/range,
                         // colour/intensity, spot cosines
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

layout(location = 0) out vec4 outColor;

// Three-stop vertical gradient: ground below the horizon, horizon at eye
// level, zenith overhead. The power curves keep the horizon band narrow,
// like a real sky, instead of a linear ramp across the whole hemisphere.
vec3 skyColor(vec3 direction) {
    float y = clamp(direction.y, -1.0, 1.0);
    vec3 color = y >= 0.0
        ? mix(frame.skyHorizon.rgb, frame.skyZenith.rgb, pow(y, 0.6))
        : mix(frame.skyHorizon.rgb, frame.skyGround.rgb, pow(-y, 0.5));
    return color * frame.skyZenith.w; // sky intensity
}

void main() {
    // inUv (0,0) is top-left; NDC y points up, hence the flip. Unproject a
    // near and a far point and take the ray between them: correct for both
    // perspective and orthographic cameras.
    vec2 ndc = vec2(inUv.x * 2.0 - 1.0, 1.0 - inUv.y * 2.0);
    vec4 nearPoint = frame.invViewProjection * vec4(ndc, 0.0, 1.0);
    vec4 farPoint = frame.invViewProjection * vec4(ndc, 1.0, 1.0);
    vec3 direction = normalize(farPoint.xyz / farPoint.w - nearPoint.xyz / nearPoint.w);

    vec3 color = skyColor(direction);

    // Sun disc + glow from the first directional light. The disc is HDR
    // bright (it tone maps to near-white with a coloured fringe); the glow
    // is a wide, faint forward-scattering halo. Both fade below the horizon
    // so a low sun does not shine through the ground colour.
    if (frame.sunDirection.w > 0.5) {
        float cosAngle = dot(direction, normalize(frame.sunDirection.xyz));
        float horizonFade = smoothstep(-0.05, 0.08, direction.y);
        float disc = smoothstep(0.9993, 0.9997, cosAngle);
        float glow = pow(max(cosAngle, 0.0), 180.0) * 0.35
                   + pow(max(cosAngle, 0.0), 8.0) * 0.06;
        color += frame.sunColor.rgb * frame.sunColor.w
               * (disc * 12.0 + glow) * horizonFade;
    }

    outColor = vec4(color, 1.0);
}
