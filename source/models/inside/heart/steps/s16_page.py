# Shapes and pictures into one file for the page, and the two small files make_manifest.py reads.
import sys, json, struct, io, os, subprocess, numpy as np
from PIL import Image
here, W = sys.argv[1:3]; ROOT = os.path.abspath(here + "/../../../.."); HERE = os.path.dirname(os.path.abspath(here + "/x")) + "/.."; sys.path[:0] = [HERE]
import parts as conf
b = open(W + "/shapes.glb", "rb").read(); n = struct.unpack("<I", b[12:16])[0]; J = json.loads(b[20:20 + n]); bin_ = b[28 + n:]
drop = {i["bufferView"] for i in J.get("images", [])}; keep = [i for i in range(len(J["bufferViews"])) if i not in drop]; new = {o: k for k, o in enumerate(keep)}; blob = bytearray(); views = []
def put(data): 
    while len(blob) % 4: blob.append(0)
    views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}); blob.extend(data); return len(views) - 1
for i in keep: v = J["bufferViews"][i]; put(bin_[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]])
for m in J["meshes"]:
    for p in m["primitives"]: d = p["extensions"]["KHR_draco_mesh_compression"]; d["bufferView"] = new[d["bufferView"]]
for a in J["accessors"]:
    if "bufferView" in a: a["bufferView"] = new[a["bufferView"]]
J["images"], J["textures"], J["samplers"] = [], [], [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]; tex = {}; size = {}
for s in ("skin", "lining", "vessels"):
    for what in ("color", "normal", "orm"):
        im = Image.open(W + "/%s_%s.png" % (s, what)).convert("RGB"); f = io.BytesIO(); im.save(f, "WEBP", quality=conf.QUALITY[what], method=6, use_sharp_yuv=True); size["%s %s" % (s, what)] = len(f.getvalue()) // 1024; J["images"].append({"bufferView": put(f.getvalue()), "mimeType": "image/webp", "name": s + "_" + what}); J["textures"].append({"sampler": 0, "extensions": {"EXT_texture_webp": {"source": len(J["images"]) - 1}}}); tex[s, what] = len(J["textures"]) - 1
for m in J["materials"]:
    s, bump, coat, rough = conf.MATERIALS[m["name"]]; t = lambda w: {"index": tex[s, w]}
    m.pop("alphaMode", None); m["pbrMetallicRoughness"] = {"baseColorTexture": t("color"), "metallicFactor": 0, "roughnessFactor": 1, "metallicRoughnessTexture": t("orm")}; m["normalTexture"] = {**t("normal"), "scale": bump}; m["occlusionTexture"] = t("orm")
    if coat: m["extensions"] = {"KHR_materials_clearcoat": {"clearcoatFactor": coat, "clearcoatRoughnessFactor": rough, "clearcoatNormalTexture": {**t("normal"), "scale": .35}}}
J["extensionsUsed"] = sorted(set(J.get("extensionsUsed", [])) | {"EXT_texture_webp"} | ({"KHR_materials_clearcoat"} if any(m.get("extensions") for m in J["materials"]) else set())); J["extensionsRequired"] = sorted(set(J.get("extensionsRequired", [])) | {"EXT_texture_webp"}); J["bufferViews"] = views; J["buffers"] = [{"byteLength": len(blob)}]; J["asset"] = {"version": "2.0", "generator": "Blender; pictures by paint.py"}
js = json.dumps(J, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4); blob += b"\0" * (-len(blob) % 4); os.makedirs(ROOT + "/web/heart", exist_ok=True); out = struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob); open(ROOT + "/web/heart/model.glb", "wb").write(out)
L = np.load(W + "/layout.npz"); names = [str(x) for x in L["names"]]; P = L["pos"]; ALIAS = {"aortic-root": "aortic-valve", "aortic-sinuses": "aorta", "pulmonary-root": "pulmonary-valve", "right-coronary-artery@end": "right-coronary-artery"}; part = np.array([ALIAS.get(x.replace("_lining", ""), x.replace("_lining", "")) for x in names])[L["obj"]]; told = {k: v for k, v in json.load(open(ROOT + "/research/inside/parts-to-describe.json"))["heart"].items() if k not in conf.CONDUCTION}; group = {p: g for g, ps in conf.GROUPS.items() for p in ps}; assert set(group) == set(part) == set(told), set(group) ^ set(part)
os.makedirs(HERE + "/tmp", exist_ok=True); json.dump({p: {"name": told[p]["name"], "systems": [group[p]]} for p in told}, open(HERE + "/tmp/parts.json", "w"), indent=1)
json.dump({"parts": {p: {"triangles": int((part == p).sum()), "size_mm": [round(float(x), 1) for x in np.ptp(P[part == p].reshape(-1, 3), axis=0)]} for p in told}, "triangles": len(P), "bytes": len(out)}, open(HERE + "/measure.json", "w"), indent=1)
print("model.glb %.2f MB, %d triangles; pictures KB:" % (len(out) / 1e6, len(P)), size); print(subprocess.run(["python3", ROOT + "/models/inside/make_manifest.py", "heart"], capture_output=True, text=True))
