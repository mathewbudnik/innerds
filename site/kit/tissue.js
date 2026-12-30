// Tissue: fine grain for a body's surfaces, drawn on the spot so that it stays sharp however close one comes.
// Muscles and tendons get fibres that run the way the model says (its "_fibre" direction at each point) and turn
// from red belly to pale tendon where the model says ("_tendon"); everything else gets a mottling and a fine
// relief. All of it is made from one small block of noise, in the model's own metres. A manifest can set the grain
// of its own tissues, or give them strands of their own width and a second colour, as in an iris:
//   "tissue": { "iris": { "strands": [0.3, 0.1], "second": "#8a6a45" }, "retina": { "mottle": 0.1, "over": 2 } }
// "clear": [0.04, 0.5] makes a tissue of clear stuff, such as a cornea: how much of it one sees looking straight
// through and at its edge. What it mirrors stays as bright as on anything wet. If it has a picture, what is drawn there
// on white shows, like the vessels in the film over the white of the eye.
// "sunk": 0.1 lets only this much of a tissue show until the parts have parted: clear stuff that lies in fluid, such as
// the lens, or what no light comes back from, such as the retina behind the pupil.
// "shine": 0.3 leaves this share of what a tissue mirrors, for flat cut faces that a large lamp would veil at some angles.
// "fields": [14, 0.8], "ink": "#4a3a42" divides a tissue into many-sided fields this many mm wide, as lobules divide a
// lung: walls in space, whose cut with the surface is drawn in ink, this strongly, unevenly, and darkest where three meet.
import * as THREE from 'three';

const CELLS = 64; // the block of noise is this many cells a side, and repeats
/** mottle: how much the colour wanders, over how many mm; relief: how rough it feels, over how many mm. */
const GRAIN = {
  bone: { mottle: 0.16, over: 7, relief: 0.32, fine: 0.9 },
  tooth: { mottle: 0.05, over: 3, relief: 0.03, fine: 0.8 },
  cartilage: { mottle: 0.08, over: 5, relief: 0.08, fine: 1.2 },
  liver: { mottle: 0.16, over: 3.2, relief: 0.16, fine: 1.3 },
  kidney: { mottle: 0.16, over: 4, relief: 0.14, fine: 1.2 },
  spleen: { mottle: 0.16, over: 4, relief: 0.16, fine: 1.3 },
  lung: { mottle: 0.26, over: 5, relief: 0.3, fine: 2 },
  brain: { mottle: 0.12, over: 5, relief: 0.14, fine: 1 },
  cerebellum: { mottle: 0.12, over: 5, relief: 0.16, fine: 0.9 },
  pancreas: { mottle: 0.2, over: 3, relief: 0.4, fine: 1.8 },
  gland: { mottle: 0.16, over: 3, relief: 0.3, fine: 1.4 },
  thymus: { mottle: 0.18, over: 3.5, relief: 0.32, fine: 1.8 },
  heart: { mottle: 0.2, over: 6, relief: 0.2, fine: 1.4 },
  skin: { mottle: 0.05, over: 12, relief: 0.05, fine: 1 },
  sclera: { mottle: 0.02, over: 3, relief: 0, fine: 1 },
  iris: { mottle: 0.3, over: 0.8, relief: 0, fine: 0.5 },
  pupil: { mottle: 0, over: 1, relief: 0, fine: 1 },
};
const PLAIN = { mottle: 0.14, over: 5, relief: 0.16, fine: 1.3 };
const FLESH = { strands: [4.2, 1.3], second: '#dccfb6', glint: [0.1, 0.055, 0.03] }; // two widths in mm; what muscle turns into; how the raised strands lighten
const STRANDS = { muscle: FLESH, tendon: FLESH };

let noise = null;
const block = () => {
  if (noise) return noise;
  let seed = 7;
  const data = Uint8Array.from({ length: CELLS ** 3 }, () => (seed = (seed * 48271) % 2147483647) >> 23);
  noise = new THREE.Data3DTexture(data, CELLS, CELLS, CELLS);
  Object.assign(noise, { format: THREE.RedFormat, type: THREE.UnsignedByteType, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, unpackAlignment: 1 });
  noise.wrapS = noise.wrapT = noise.wrapR = THREE.RepeatWrapping;
  noise.needsUpdate = true;
  return noise;
};

/** Add a change to a material's shader, on top of any it already has. */
export const amend = (material, key, change) => {
  const before = material.onBeforeCompile;
  const was = material.customProgramCacheKey();
  material.onBeforeCompile = function (shader, renderer) {
    before.call(this, shader, renderer);
    change(shader);
  };
  material.customProgramCacheKey = () => `${was} ${key}`;
};

const FIBRES = `
  // Fibres: noise smeared out along their direction, at two widths. Its slope across them tilts the light.
  float strands(vec3 p, vec3 along, float wide) {
    vec3 q = p / (wide * ${CELLS}.0);
    vec3 step = along * ${(1.5 / CELLS).toFixed(6)};
    float sum = 0.0;
    for (int i = -4; i <= 4; i++) sum += texture(tissueNoise, q + step * float(i)).r;
    return (sum / 9.0 - 0.5) * 5.0;
  }`;
const LAY_FIBRES = `
  {
    vec3 along = normalize(vFibre);
    vec3 across = normalize(cross(vFacing, along));
    vec2 wide = strandWidth;
    vec2 h = vec2(strands(vSpot, along, wide.x), strands(vSpot, along, wide.y));
    vec2 beside = vec2(strands(vSpot + across * wide.x * 0.5, along, wide.x), strands(vSpot + across * wide.y * 0.5, along, wide.y));
    float edge = vTendon + 0.9 * (h.x + 0.6 * h.y) * vTendon * (1.0 - vTendon);
    float sinew = smoothstep(0.3, 0.7, edge);
    float relief = dot(h, vec2(0.6, 0.5));
    vec3 paint = diffuseColor.rgb / diffuse;
    vec3 red = diffuse * (1.0 + 0.3 * relief) + strandGlint * smoothstep(0.35, 1.1, relief);
    vec3 pale = tendonColor * (1.0 + 0.10 * relief);
    diffuseColor.rgb = paint * mix(red, pale, sinew);
    roughnessFactor = mix(roughnessFactor, 0.36, sinew) + 0.10 * relief;
    normal = normalize(normal - normalize(normalMatrix * across) * dot(beside - h, vec2(0.30, 0.22)) * mix(1.0, 0.6, sinew) * faceDirection);
  }`;
const LAY_GRAIN = `
  {
    vec3 q = vSpot / (grain.y * ${CELLS}.0);
    float wander = texture(tissueNoise, q).r + 0.5 * texture(tissueNoise, q * 2.3 + 0.37).r - 0.75;
    vec3 f = vSpot / (grain.w * ${CELLS}.0);
    float here = texture(tissueNoise, f).r;
    vec2 on = vec2(${(1 / CELLS).toFixed(6)}, 0.0); // a whole cell ahead and behind: within one cell the slope would be the same all over, and the cells show as squares in a highlight
    vec3 slope = 0.5 * vec3(texture(tissueNoise, f + on.xyy).r - texture(tissueNoise, f - on.xyy).r, texture(tissueNoise, f + on.yxy).r - texture(tissueNoise, f - on.yxy).r, texture(tissueNoise, f + on.yyx).r - texture(tissueNoise, f - on.yyx).r);
    slope -= vFacing * dot(slope, vFacing);
    diffuseColor.rgb *= 1.0 + grain.x * (2.0 * wander + 0.8 * (here - 0.5)) * vec3(0.9, 1.0, 1.1);
    normal = normalize(normal - normalMatrix * slope * grain.z * faceDirection);
  }`;

const FIELDS = `
  uvec3 scatter(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
  }
  // How far it is along the surface to the wall between the two nearest fields, and to where a third one meets them (in field widths).
  vec2 walls(vec3 p, vec3 facing) {
    vec3 cell = floor(p);
    vec3 a = vec3(9.0), b = vec3(9.0);
    float near = 99.0, next = 99.0, third = 99.0;
    for (int i = 0; i < 27; i++) {
      vec3 c = vec3(i % 3, (i / 3) % 3, i / 9) - 1.0;
      vec3 r = c + 0.15 + 0.7 * vec3(scatter(uvec3(ivec3(cell + c) + 4096)) >> 16u) / 65535.0 - (p - cell);
      float d = dot(r, r);
      if (d < near) { third = next; next = near; b = a; near = d; a = r; }
      else if (d < next) { third = next; next = d; b = r; }
      else if (d < third) third = d;
    }
    vec3 across = normalize(b - a);
    return vec2(dot(0.5 * (a + b), across) / max(length(cross(across, facing)), 0.25), sqrt(third) - sqrt(near));
  }`;
const LAY_FIELDS = `
  {
    vec3 q = vSpot / fields.x;
    vec3 bend = vec3(texture(tissueNoise, q * 0.045).r, texture(tissueNoise, q * 0.045 + 0.31).r, texture(tissueNoise, q * 0.045 + 0.67).r) - 0.5;
    float patchy = texture(tissueNoise, q * 0.021 + 0.5).r, uneven = texture(tissueNoise, q * 0.09 + 0.2).r;
    float broken = texture(tissueNoise, q * 0.21 + 0.8).r;
    vec2 wall = walls(q + bend * 0.55, vFacing);
    float corner = 1.0 - smoothstep(0.0, 0.28, wall.y);
    float wide = mix(0.004, 0.026, uneven * broken * 2.0) * (1.0 + 0.8 * corner);
    float soft = max(fwidth(wall.x), 0.010);
    float line = (1.0 - smoothstep(wide - soft, wide + soft, wall.x)) * min(1.0, 2.0 * wide / soft);
    float dark = smoothstep(0.40, 0.66, 0.30 * uneven + 0.30 * broken + 0.40 * patchy + 0.14 * corner);
    float haze = (1.0 - smoothstep(0.0, 0.20, wall.x)) * smoothstep(0.46, 0.66, patchy);
    float ink = max(line * mix(0.22, 1.0, dark), 0.22 * haze); // every wall shows a little; carbon gathers along some
    diffuseColor.rgb = mix(diffuseColor.rgb * (1.0 + 0.16 * (patchy - 0.5) + 0.05 * smoothstep(0.0, 0.3, wall.x)), fieldInk, ink * fields.y);
  }`;

// Light that cannot get in while the parts lie together ("_near" in the model), let in as they part.
const inPlace = (sunk) => `\noutgoingLight *= mix(vNear${sunk ? ` * ${sunk.toFixed(3)}` : ''}, 1.0, parted);\n`;
const clear = (sunk, parted) => `
  {
    float veil = mix(clearness.y, clearness.x, pow(abs(dot(normal, normalize(vViewPosition))), 1.4));
    #ifdef USE_MAP
      // The picture, taken off its white: how much is drawn here, and in what colour.
      float ink = 1.0 - min(sampledDiffuseColor.r, min(sampledDiffuseColor.g, sampledDiffuseColor.b));
      vec3 mark = 1.0 - (1.0 - sampledDiffuseColor.rgb) / max(ink, 0.001);
      vec3 onWhite = totalDiffuse / max(sampledDiffuseColor.rgb, vec3(0.02));
      float both = ink + (1.0 - ink) * veil;
      totalDiffuse = onWhite * (mark * ink + veil * (1.0 - ink)) / max(both, 0.001);
      veil = both;
    #endif
    ${sunk ? `float out_of_it = mix(${sunk.toFixed(3)}, 1.0, parted);\n    veil *= out_of_it;\n    totalSpecular *= out_of_it;` : ''}
    ${parted ? 'totalSpecular *= mix(vNear, 1.0, parted);\n    totalDiffuse *= mix(vNear, 1.0, parted);' : ''}
    float shine = clamp(max(totalSpecular.r, max(totalSpecular.g, totalSpecular.b)), 0.0, 1.0);
    diffuseColor.a = veil + (1.0 - veil) * shine;
    outgoingLight = (totalDiffuse * veil + totalSpecular) / max(diffuseColor.a, 0.001);
  }`;

/** Give a material the grain of the tissue it is named after. `parted` goes from 0 to 1 as the parts leave their places. */
export function tissue(material, own = {}, parted = null) {
  const kind = material.name.replace(/\.\d+$/, '');
  const g = { ...(STRANDS[kind] ?? GRAIN[kind] ?? PLAIN), ...own[kind] };
  const fibrous = Boolean(g.strands);
  const uniforms = {
    tissueNoise: { value: block() },
    ...(fibrous
      ? { tendonColor: { value: new THREE.Color(g.second ?? material.color) }, strandWidth: { value: new THREE.Vector2(...g.strands).divideScalar(1000) }, strandGlint: { value: g.glint ? new THREE.Color(...g.glint) : material.color.clone().multiplyScalar(0.3) } }
      : { grain: { value: new THREE.Vector4(g.mottle, g.over / 1000, g.relief, g.fine / 1000) } }),
    ...(g.fields && { fields: { value: new THREE.Vector2(g.fields[0] / 1000, g.fields[1]) }, fieldInk: { value: new THREE.Color(g.ink ?? '#4a3a42') } }),
    ...(parted && { parted }),
    ...(g.clear && { clearness: { value: new THREE.Vector2(...g.clear) } }),
  };
  if (g.clear) Object.assign(material, { transparent: true, depthWrite: false, side: THREE.FrontSide });
  amend(material, `${fibrous ? 'fibres' : 'grain'}${g.fields ? ' fields' : ''}${parted ? ' parted' : ''}${g.clear ? ' clear' : ''}${parted && g.sunk ? ` sunk ${g.sunk}` : ''}${g.shine !== undefined ? ` shine ${g.shine}` : ''}`, (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\nvarying vec3 vSpot;\nvarying vec3 vFacing;\n${fibrous ? 'attribute vec3 _fibre;\nattribute float _tendon;\nvarying vec3 vFibre;\nvarying float vTendon;' : ''}${parted ? '\nattribute float _near;\nvarying float vNear;' : ''}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>\nvSpot = position;\nvFacing = normal;\n${fibrous ? 'vFibre = _fibre;\nvTendon = _tendon;' : ''}${parted ? '\nvNear = _near;' : ''}`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\nuniform mat3 normalMatrix;\nuniform highp sampler3D tissueNoise;\nuniform vec3 tendonColor;\nuniform vec2 strandWidth;\nuniform vec3 strandGlint;\nuniform vec4 grain;\nvarying vec3 vSpot;\nvarying vec3 vFacing;\n${fibrous ? `varying vec3 vFibre;\nvarying float vTendon;\n${FIBRES}` : ''}${parted ? 'uniform float parted;\nvarying float vNear;\n' : ''}${g.clear ? 'uniform vec2 clearness;\n' : ''}${g.fields ? `uniform vec2 fields;\nuniform vec3 fieldInk;\n${FIELDS}` : ''}`)
      // Light the side the viewer sees, whichever way round its triangles run.
      .replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace('gl_FrontFacing', 'dot(vNormal, cross(dFdx(vViewPosition), dFdy(vViewPosition))) >= 0.0'))
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>\n${fibrous ? LAY_FIBRES : LAY_GRAIN}${g.fields ? LAY_FIELDS : ''}`)
      .replace('#include <opaque_fragment>', `${g.clear ? clear(parted && g.sunk, parted) : ''}${g.shine !== undefined ? `outgoingLight -= ${(1 - g.shine).toFixed(3)} * totalSpecular;\n` : ''}${parted && !g.clear ? inPlace(g.sunk) : ''}\n#include <opaque_fragment>`);
  });
}
