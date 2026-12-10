/**
 * Custom GLSL shaders for:
 *  1) Morphing 6,476-exoplanet universe (Solar Neighborhood <-> Physics Feature Space)
 *  2) Procedural host star surface + Fresnel corona
 *  3) Procedural exoplanet biome / cloud / ocean / gas-giant / lava + Rayleigh atmosphere
 */

const SIMPLEX_NOISE_3D = /* glsl */ `
vec4 permute(vec4 x) { return mod(((x * 34.0) + 1.0) * x, 289.0); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
  const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

  vec3 i = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);

  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);

  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;

  i = mod(i, 289.0);
  vec4 p = permute(permute(permute(
             i.z + vec4(0.0, i1.z, i2.z, 1.0))
           + i.y + vec4(0.0, i1.y, i2.y, 1.0))
           + i.x + vec4(0.0, i1.x, i2.x, 1.0));

  float n_ = 1.0 / 7.0;
  vec3 ns = n_ * D.wyz - D.xzx;

  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);

  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);

  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);

  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));

  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);

  vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;

  vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

float fbm(vec3 p) {
  float value = 0.0;
  float amp = 0.5;
  float freq = 1.0;
  for (int i = 0; i < 5; i++) {
    value += amp * snoise(p * freq);
    freq *= 2.04;
    amp *= 0.5;
  }
  return value;
}
`;

export const UNIVERSE_VERT = /* glsl */ `
attribute vec3 aPosGalactic;
attribute vec3 aPosPhysics;
attribute vec3 aColor;
attribute float aSize;
attribute float aAlpha;
attribute float aRing;

uniform float uMorph;
uniform float uTime;
uniform float uPixelRatio;
uniform float uDimFactor;

varying vec3 vColor;
varying float vAlpha;
varying float vRing;
varying float vPulse;

void main() {
  float t = uMorph;
  // Smooth cubic Hermite ease
  float ease = t * t * (3.0 - 2.0 * t);
  vec3 pos = mix(aPosGalactic, aPosPhysics, ease);

  // Gentle orbital swirl during mid-transition for spatial depth
  float mid = sin(ease * 3.14159265);
  float angle = mid * 0.22;
  float ca = cos(angle);
  float sa = sin(angle);
  pos.xz = mat2(ca, -sa, sa, ca) * pos.xz;

  vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
  gl_Position = projectionMatrix * mvPosition;

  float pulse = 1.0 + 0.14 * sin(uTime * 2.6 + pos.x * 0.35 + pos.y * 0.25) * step(0.5, aRing);
  float distScale = 230.0 / max(-mvPosition.z, 6.0);
  float ptSize = aSize * pulse * distScale * uPixelRatio;
  gl_PointSize = clamp(ptSize, 1.4 * uPixelRatio, 46.0 * uPixelRatio);

  vColor = aColor;
  vAlpha = aAlpha * uDimFactor;
  vRing = aRing;
  vPulse = pulse;
}
`;

export const UNIVERSE_FRAG = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
varying float vRing;
varying float vPulse;

void main() {
  if (vAlpha <= 0.005) discard;
  vec2 uv = gl_PointCoord - vec2(0.5);
  float d = length(uv) * 2.0;
  if (d > 1.0) discard;

  // Crisp luminous core + soft exponential halo
  float core = smoothstep(0.42, 0.0, d);
  float halo = exp(-d * d * 4.2) * 0.72;
  float alpha = (core * 0.95 + halo) * vAlpha;

  vec3 col = mix(vColor, vec3(1.0), core * 0.58);

  // Optional crisp outer target ring for highlighted / new candidates / misses
  if (vRing > 0.5) {
    float ringDist = abs(d - 0.78);
    float ring = smoothstep(0.11, 0.02, ringDist) * 0.92;
    alpha = max(alpha, ring * vAlpha);
    col = mix(col, vColor * 1.25 + vec3(0.12), ring * 0.85);
  }

  gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
}
`;

export const STAR_VERT = /* glsl */ `
varying vec3 vNormal;
varying vec3 vWorldPos;
varying vec3 vLocalPos;

void main() {
  vLocalPos = normalize(position);
  vNormal = normalize(normalMatrix * normal);
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const STAR_FRAG = /* glsl */ `
${SIMPLEX_NOISE_3D}

uniform float uTime;
uniform vec3 uStarColor;

varying vec3 vNormal;
varying vec3 vWorldPos;
varying vec3 vLocalPos;

void main() {
  vec3 p = vLocalPos * 3.8;
  float n1 = fbm(p + vec3(uTime * 0.08, -uTime * 0.05, uTime * 0.04));
  float n2 = snoise(p * 2.6 - vec3(uTime * 0.14));
  float gran = clamp(0.55 + 0.35 * n1 + 0.2 * n2, 0.0, 1.2);

  // View-dependent limb darkening + incandescent white-hot core
  vec3 viewDir = normalize(cameraPosition - vWorldPos);
  float ndotv = clamp(dot(normalize(vNormal), viewDir), 0.0, 1.0);
  float limb = pow(ndotv, 0.45);

  vec3 coolEdge = uStarColor * 0.55;
  vec3 midSurf = uStarColor * 1.25;
  vec3 hotCore = mix(uStarColor, vec3(1.0, 0.99, 0.95), 0.72);

  vec3 col = mix(coolEdge, midSurf, limb);
  col = mix(col, hotCore, clamp(gran * limb * 0.85, 0.0, 1.0));
  // Subtle bright corona edge rim
  col += uStarColor * pow(1.0 - ndotv, 3.0) * 0.5;

  gl_FragColor = vec4(col, 1.0);
}
`;

export const CORONA_VERT = /* glsl */ `
varying vec3 vNormal;
varying vec3 vViewDir;

void main() {
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vNormal = normalize(normalMatrix * normal);
  vViewDir = normalize(-mvPos.xyz);
  gl_Position = projectionMatrix * mvPos;
}
`;

export const CORONA_FRAG = /* glsl */ `
uniform vec3 uColor;
uniform float uIntensity;

varying vec3 vNormal;
varying vec3 vViewDir;

void main() {
  float rim = clamp(1.0 - abs(dot(normalize(vNormal), normalize(vViewDir))), 0.0, 1.0);
  float glow = pow(rim, 2.6) * uIntensity;
  gl_FragColor = vec4(uColor * glow, glow);
}
`;

export const PLANET_VERT = /* glsl */ `
varying vec3 vLocalPos;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;

void main() {
  vLocalPos = normalize(position);
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const PLANET_FRAG = /* glsl */ `
${SIMPLEX_NOISE_3D}

uniform float uTime;
uniform vec3 uLightDir;
uniform vec3 uStarColor;
uniform float uRadiusRe;
uniform float uTempK;
uniform float uHabProb;
uniform float uSeed;

varying vec3 vLocalPos;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;

void main() {
  vec3 p = vLocalPos;
  vec3 seedOff = vec3(uSeed * 13.7, uSeed * 7.3, uSeed * 19.1);

  float lat = abs(p.y);
  float nBase = fbm(p * 2.5 + seedOff);
  float nDetail = fbm(p * 6.5 - seedOff * 0.5);
  float nCloud = fbm(p * 3.4 + vec3(uTime * 0.045, 0.0, -uTime * 0.025) + seedOff * 1.3);

  vec3 surfCol = vec3(0.5);
  float specMask = 0.0;
  vec3 emissive = vec3(0.0);
  vec3 atmoColor = vec3(0.32, 0.62, 1.0);
  float atmoStrength = 0.55;

  if (uRadiusRe > 4.2) {
    // Gas Giant: turbulent zonal bands + storms
    float warp = fbm(p * 3.2 + seedOff) * 0.35;
    float bands = sin((p.y + warp) * 17.0) * 0.5 + 0.5;
    float bands2 = sin((p.y - warp * 0.7) * 31.0) * 0.5 + 0.5;

    if (uTempK > 850.0) {
      // Hot Jupiter: dark indigo / charred ember bands + glowing thermal fissures
      vec3 c1 = vec3(0.14, 0.11, 0.16);
      vec3 c2 = vec3(0.48, 0.24, 0.16);
      vec3 c3 = vec3(0.95, 0.48, 0.18);
      surfCol = mix(c1, c2, bands);
      surfCol = mix(surfCol, c3, smoothstep(0.65, 0.95, bands2 * (0.5 + 0.5 * nDetail)));
      atmoColor = vec3(1.0, 0.45, 0.2);
      atmoStrength = 0.75;
      emissive = vec3(0.9, 0.28, 0.06) * smoothstep(0.55, 0.92, bands) * clamp((uTempK - 850.0) / 800.0, 0.0, 0.85);
    } else if (uTempK < 180.0) {
      // Cold Ice Giant (Neptune/Uranus palette)
      vec3 c1 = vec3(0.14, 0.36, 0.68);
      vec3 c2 = vec3(0.28, 0.62, 0.82);
      vec3 c3 = vec3(0.66, 0.86, 0.96);
      surfCol = mix(c1, c2, bands);
      surfCol = mix(surfCol, c3, bands2 * 0.35);
      atmoColor = vec3(0.35, 0.75, 1.0);
      atmoStrength = 0.75;
    } else {
      // Warm Jovian (ochre, cream, terracotta bands)
      vec3 c1 = vec3(0.55, 0.38, 0.25);
      vec3 c2 = vec3(0.84, 0.72, 0.56);
      vec3 c3 = vec3(0.68, 0.42, 0.28);
      surfCol = mix(c1, c2, bands);
      surfCol = mix(surfCol, c3, bands2 * 0.42);
      atmoColor = vec3(0.85, 0.72, 0.55);
      atmoStrength = 0.5;
    }
  } else if (uRadiusRe > 2.05) {
    // Sub-Neptune / Hycean / Mini-Neptune
    float swirl = fbm(p * 3.8 + vec3(uTime * 0.03, 0.0, 0.0) + seedOff);
    vec3 deep = uTempK > 550.0 ? vec3(0.32, 0.22, 0.38) : vec3(0.08, 0.26, 0.48);
    vec3 haze = uTempK > 550.0 ? vec3(0.75, 0.55, 0.45) : vec3(0.24, 0.68, 0.78);
    surfCol = mix(deep, haze, clamp(0.5 + 0.55 * swirl, 0.0, 1.0));
    surfCol = mix(surfCol, vec3(0.86, 0.94, 0.98), smoothstep(0.25, 0.72, nCloud) * 0.45);
    specMask = 0.35;
    atmoColor = uTempK > 550.0 ? vec3(0.85, 0.55, 0.45) : vec3(0.25, 0.82, 0.95);
    atmoStrength = 0.85;
  } else {
    // Terrestrial / Super-Earth (R <= 2.05 R_earth)
    if (uTempK > 620.0) {
      // Magma / Lava World
      float crack = 1.0 - abs(snoise(p * 5.2 + seedOff));
      float lava = smoothstep(0.74, 0.94, crack) * clamp((uTempK - 580.0) / 500.0, 0.15, 1.0);
      vec3 basalt = mix(vec3(0.08, 0.08, 0.09), vec3(0.22, 0.16, 0.14), clamp(0.5 + nDetail, 0.0, 1.0));
      vec3 magma = mix(vec3(1.0, 0.26, 0.04), vec3(1.0, 0.82, 0.3), lava);
      surfCol = mix(basalt, magma, lava);
      emissive = magma * lava * 1.15;
      atmoColor = vec3(1.0, 0.38, 0.14);
      atmoStrength = 0.45;
    } else if (uTempK > 345.0) {
      // Scorched Arid / Venusian World
      vec3 dust = mix(vec3(0.52, 0.32, 0.20), vec3(0.78, 0.56, 0.34), clamp(0.5 + nBase, 0.0, 1.0));
      vec3 canyon = vec3(0.32, 0.18, 0.12);
      surfCol = mix(canyon, dust, smoothstep(-0.3, 0.45, nBase + nDetail * 0.3));
      surfCol = mix(surfCol, vec3(0.92, 0.82, 0.62), smoothstep(0.2, 0.75, nCloud) * 0.32);
      atmoColor = vec3(0.95, 0.72, 0.42);
      atmoStrength = 0.62;
    } else if (uTempK < 185.0) {
      // Glaciated Frozen World
      vec3 ice = mix(vec3(0.58, 0.72, 0.84), vec3(0.88, 0.94, 0.99), clamp(0.5 + nBase, 0.0, 1.0));
      float ridge = smoothstep(0.55, 0.88, abs(snoise(p * 6.0 + seedOff)));
      surfCol = mix(ice, vec3(0.35, 0.52, 0.68), ridge * 0.45);
      specMask = 0.32;
      atmoColor = vec3(0.52, 0.82, 1.0);
      atmoStrength = 0.45;
    } else {
      // Temperate Habitable Terrestrial World!
      float seaLevel = mix(0.05, -0.08, clamp(uHabProb, 0.0, 1.0));
      float elev = nBase + 0.32 * nDetail;
      bool isOcean = elev < seaLevel;

      if (isOcean) {
        float depth = clamp((seaLevel - elev) * 2.5, 0.0, 1.0);
        vec3 shallow = vec3(0.06, 0.44, 0.56);
        vec3 deepOcean = vec3(0.02, 0.14, 0.34);
        surfCol = mix(shallow, deepOcean, depth);
        specMask = 0.85;
      } else {
        float h = clamp((elev - seaLevel) * 2.4, 0.0, 1.0);
        float moisture = clamp(0.5 + 0.5 * snoise(p * 3.1 - seedOff) + uHabProb * 0.25, 0.0, 1.0);
        vec3 lush = vec3(0.11, 0.42, 0.24);
        vec3 savanna = vec3(0.52, 0.48, 0.28);
        vec3 rock = vec3(0.42, 0.39, 0.36);
        vec3 snow = vec3(0.92, 0.95, 0.98);
        surfCol = mix(savanna, lush, moisture);
        surfCol = mix(surfCol, rock, smoothstep(0.35, 0.78, h));
        surfCol = mix(surfCol, snow, smoothstep(0.75, 0.95, h));
        specMask = 0.06;
      }

      // Dynamic polar ice caps scaled by equilibrium temperature
      float iceThreshold = clamp(0.56 + (uTempK - 220.0) / 280.0, 0.42, 0.88);
      float iceCap = smoothstep(iceThreshold - 0.08, iceThreshold + 0.06, lat + nDetail * 0.08);
      surfCol = mix(surfCol, vec3(0.92, 0.96, 1.0), iceCap);
      specMask = mix(specMask, 0.25, iceCap);

      // Drifting translucent cloud deck
      float clouds = smoothstep(0.16, 0.62, nCloud) * 0.72;
      surfCol = mix(surfCol, vec3(0.96, 0.98, 1.0), clouds);
      specMask *= (1.0 - clouds);

      atmoColor = mix(vec3(0.36, 0.68, 1.0), vec3(0.24, 0.86, 0.78), clamp(uHabProb * 0.5, 0.0, 0.5));
      atmoStrength = 0.85;
    }
  }

  // Lighting: directional star light + subtle night-side bounce + specular ocean glint + Fresnel atmosphere
  vec3 N = normalize(vWorldNormal);
  vec3 L = normalize(uLightDir);
  vec3 V = normalize(cameraPosition - vWorldPos);

  float ndotl = dot(N, L);
  float diff = smoothstep(-0.14, 0.92, ndotl);
  float ambient = 0.065;

  // Star tint blended cleanly so habitable planets remain crisp under M-dwarfs
  vec3 lightTint = mix(vec3(1.0), uStarColor, 0.35);

  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 42.0) * specMask * smoothstep(0.0, 0.25, ndotl) * 0.65;

  // Atmospheric Fresnel scattering strongest near the lit limb
  float fresnel = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 3.1);
  float dayLit = smoothstep(-0.25, 0.45, ndotl);
  vec3 atmo = atmoColor * fresnel * atmoStrength * (0.18 + 0.92 * dayLit);

  vec3 finalCol = surfCol * lightTint * (ambient + diff * 1.05) + lightTint * spec + atmo + emissive;
  gl_FragColor = vec4(finalCol, 1.0);
}
`;
