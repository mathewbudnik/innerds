// Threads: what is thinner than a pixel from across the room, such as the last branches of the nerves. Their file holds
// them as lines with a radius at every point ("_radius", in hundredths of a mm). Each becomes a ribbon that turns to face the viewer
// and is lit as if it were round. It is never drawn thinner than a hair on the screen, only fainter, so that it neither
// flickers nor disappears.
import * as THREE from 'three';
import { amend } from './tissue.js';

const HAIR = 0.8; // the least width, in CSS px
const FAINTEST = 0.45; // how much is left of the thinnest
export const DEEP = [1.8, 2.8]; // metres from the viewer: up to the first the threads deep in the trunk show fully, beyond the second not at all

/** Half the width of a hair, in metres, seen from one metre away: shared by all threads, set by measure(). */
const hair = { value: 0 };
export const measure = (camera, height) => (hair.value = (HAIR * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / height);

/** A mesh of ribbons from line segments. Uniforms: dim and cover as on any part, chosen: 0 to 1 toward the accent colour. */
export function threads(lines, like, uniforms) {
  const { position, _radius } = lines.geometry.attributes;
  const pairs = lines.geometry.index;
  const n = position.count;
  const [at, along, side, radius] = [new Float32Array(6 * n), new Float32Array(6 * n), new Float32Array(2 * n), new Float32Array(2 * n)];
  const points = new Float32Array(3 * n);
  const [a, b] = [new THREE.Vector3(), new THREE.Vector3()];
  for (let i = 0; i < n; i++) {
    a.fromBufferAttribute(position, i).applyMatrix4(lines.matrixWorld).toArray(points, 3 * i);
    for (const k of [2 * i, 2 * i + 1]) {
      a.toArray(at, 3 * k);
      side[k] = k % 2 ? 1 : -1;
      radius[k] = _radius.getX(i) * 1e-5;
    }
  }
  const faces = new Uint32Array(3 * pairs.count);
  for (let s = 0; s < pairs.count; s += 2) {
    const [i, j] = [pairs.getX(s), pairs.getX(s + 1)];
    b.fromArray(points, 3 * j).sub(a.fromArray(points, 3 * i)).normalize();
    for (const k of [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]) for (let c = 0; c < 3; c++) along[3 * k + c] += b.getComponent(c); // at a bend, the mean of both directions
    faces.set([2 * i, 2 * i + 1, 2 * j, 2 * i + 1, 2 * j + 1, 2 * j], 3 * s);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(at, 3));
  geometry.setAttribute('along', new THREE.BufferAttribute(along, 3));
  geometry.setAttribute('side', new THREE.BufferAttribute(side, 1));
  geometry.setAttribute('radius', new THREE.BufferAttribute(radius, 1));
  geometry.setIndex(new THREE.BufferAttribute(faces, 1));

  const material = new THREE.MeshStandardMaterial({ color: like.color, roughness: like.roughness, transparent: true, depthWrite: false, side: THREE.DoubleSide });
  const { inner } = lines.userData;
  amend(material, inner ? 'threads, inner' : 'threads', (shader) => {
    Object.assign(shader.uniforms, uniforms, { hair });
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec3 along;\nattribute float side;\nattribute float radius;\nuniform float hair;\nvarying vec3 vAcross;\nvarying vec3 vThread;')
      .replace('#include <beginnormal_vertex>', 'vec3 objectNormal = vec3(0.0, 0.0, 1.0);')
      .replace('#include <project_vertex>', `#include <project_vertex>
        vec3 across = cross(normalize(normalMatrix * along), normalize(mvPosition.xyz));
        vAcross = across / max(length(across), 0.001);
        float wide = max(radius, hair * -mvPosition.z);
        vThread = vec3(side, radius / wide, ${inner ? `1.0 - smoothstep(${DEEP[0].toFixed(2)}, ${DEEP[1].toFixed(2)}, -mvPosition.z)` : '1.0'});
        mvPosition.xyz += vAcross * side * wide;
        gl_Position = projectionMatrix * mvPosition;`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform float dim;\nuniform float cover;\nuniform float chosen;\nuniform vec3 accent;\nvarying vec3 vAcross;\nvarying vec3 vThread;')
      .replace('#include <normal_fragment_maps>', 'normal = normalize(vAcross * vThread.x + normalize(vViewPosition) * sqrt(max(0.0, 1.0 - vThread.x * vThread.x)));')
      .replace('#include <opaque_fragment>', `outgoingLight = mix(outgoingLight, accent, chosen) * dim;
        diffuseColor.a = cover * mix(${FAINTEST.toFixed(2)}, 1.0, vThread.y) * max(vThread.z, min(1.0, 2.0 * chosen));\n#include <opaque_fragment>`);
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.userData.points = points;
  return mesh;
}
