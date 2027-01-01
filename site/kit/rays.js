// Rays through a model of many parts, quickly: each mesh's triangles are sorted once, when a ray first comes near
// it, into a tree of boxes, so that a ray looks at a few dozen triangles and not at all of them.
import * as THREE from 'three';

const LEAF = 8; // triangles in the smallest boxes
const trees = new WeakMap();

export function treeOf(geometry) {
  let tree = trees.get(geometry);
  if (tree) return tree;
  const at = geometry.attributes.position;
  const index = geometry.index;
  const n = (index ? index.count : at.count) / 3;
  const corner = (i) => (index ? index.getX(i) : i);
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox;
  const size = Math.max(max.x - min.x, max.y - min.y, max.z - min.z, 1e-12);
  // Triangles in the order of a Z-shaped curve through space, by their middles.
  const spread = (v) => {
    v = (v | (v << 16)) & 0x030000ff;
    v = (v | (v << 8)) & 0x0300f00f;
    v = (v | (v << 4)) & 0x030c30c3;
    return (v | (v << 2)) & 0x09249249;
  };
  const keys = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    const [a, b, c] = [corner(3 * t), corner(3 * t + 1), corner(3 * t + 2)];
    const cell = (get, low) => Math.min(1023, Math.floor(((get(a) + get(b) + get(c)) / 3 - low) / size * 1023));
    const key = spread(cell((i) => at.getX(i), min.x)) * 4 + spread(cell((i) => at.getY(i), min.y)) * 2 + spread(cell((i) => at.getZ(i), min.z));
    keys[t] = key * 2 ** 20 + t; // the triangle's number rides along in the low digits
  }
  keys.sort();
  const corners = new Float32Array(n * 9);
  for (let k = 0; k < n; k++) {
    const t = keys[k] % 2 ** 20;
    for (let j = 0; j < 3; j++) {
      const i = corner(3 * t + j);
      corners[9 * k + 3 * j] = at.getX(i);
      corners[9 * k + 3 * j + 1] = at.getY(i);
      corners[9 * k + 3 * j + 2] = at.getZ(i);
    }
  }
  // Boxes in a full binary tree: node i has children 2i + 1 and 2i + 2; the leaves are the last row.
  const leaves = 2 ** Math.ceil(Math.log2(Math.max(1, Math.ceil(n / LEAF))));
  const boxes = new Float32Array((2 * leaves - 1) * 6);
  for (let node = 2 * leaves - 2; node >= 0; node--) {
    const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    if (node >= leaves - 1) {
      const from = (node - leaves + 1) * LEAF;
      for (let i = 9 * from; i < 9 * Math.min(n, from + LEAF); i++) {
        box[i % 3] = Math.min(box[i % 3], corners[i]);
        box[(i % 3) + 3] = Math.max(box[(i % 3) + 3], corners[i]);
      }
    } else {
      for (const child of [12 * node + 6, 12 * node + 12]) for (let k = 0; k < 3; k++) {
        box[k] = Math.min(box[k], boxes[child + k]);
        box[k + 3] = Math.max(box[k + 3], boxes[child + k + 3]);
      }
    }
    boxes.set(box, 6 * node);
  }
  tree = { corners, boxes, leaves, n };
  trees.set(geometry, tree);
  return tree;
}

const inverse = new THREE.Matrix4();
const ray = new THREE.Ray();
const sphere = new THREE.Sphere();
const [a, b, c, spot] = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];

/** To stand in for a mesh's own raycast(): reports only the nearest place where the ray meets it, from either side. */
export function raycast(raycaster, hits) {
  const { geometry, matrixWorld } = this;
  if (!geometry.boundingSphere) geometry.computeBoundingSphere();
  sphere.copy(geometry.boundingSphere).applyMatrix4(matrixWorld);
  if (!raycaster.ray.intersectsSphere(sphere)) return;
  ray.copy(raycaster.ray).applyMatrix4(inverse.copy(matrixWorld).invert());
  const { corners, boxes, leaves, n } = treeOf(geometry);
  const [o, d] = [ray.origin, ray.direction];
  const [ix, iy, iz] = [1 / d.x, 1 / d.y, 1 / d.z];
  let best = raycaster.far; // the models are never scaled, so a distance here is a distance in the world
  let found = null;
  const stack = [0];
  while (stack.length) {
    const node = stack.pop();
    const k = 6 * node;
    const [x0, x1] = [(boxes[k] - o.x) * ix, (boxes[k + 3] - o.x) * ix];
    const [y0, y1] = [(boxes[k + 1] - o.y) * iy, (boxes[k + 4] - o.y) * iy];
    const [z0, z1] = [(boxes[k + 2] - o.z) * iz, (boxes[k + 5] - o.z) * iz];
    const enter = Math.max(Math.min(x0, x1), Math.min(y0, y1), Math.min(z0, z1), raycaster.near);
    const leave = Math.min(Math.max(x0, x1), Math.max(y0, y1), Math.max(z0, z1), best);
    if (!(enter <= leave)) continue;
    if (node < leaves - 1) {
      stack.push(2 * node + 1, 2 * node + 2);
      continue;
    }
    const from = (node - leaves + 1) * LEAF;
    for (let t = from; t < Math.min(n, from + LEAF); t++) {
      a.fromArray(corners, 9 * t);
      b.fromArray(corners, 9 * t + 3);
      c.fromArray(corners, 9 * t + 6);
      if (!ray.intersectTriangle(a, b, c, false, spot)) continue;
      const distance = spot.distanceTo(o);
      if (distance < raycaster.near || distance > best) continue;
      best = distance;
      found = (found ?? new THREE.Vector3()).copy(spot);
    }
  }
  if (found) hits.push({ distance: best, point: found.applyMatrix4(matrixWorld), object: this });
}
