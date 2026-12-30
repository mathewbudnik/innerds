# The conducting system, 4 of 4: puts it into web/heart/model.glb (an earlier one is taken out first; all else stays as it is, byte for byte), into the two small files make_manifest.py reads, and writes the page.
import sys, json, struct, os, subprocess, numpy as np
here, W = sys.argv[1:3]; ROOT = os.path.abspath(here + "/../../../.."); HERE = os.path.abspath(here + "/.."); sys.path.insert(0, HERE); import parts as conf
def read(path): b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]
MODEL = ROOT + "/web/heart/model.glb"; J, B = read(MODEL); N, C = read(W + "/conduction.glb"); blob = bytearray()
def store(g, data, v): 
    while len(blob) % 4: blob.append(0)
    o = v.get("byteOffset", 0); w = {**v, "buffer": 0, "byteOffset": len(blob)}; blob.extend(data[o:o + v["byteLength"]]); views.append(w); return len(views) - 1
new, views = {k: [] for k in ("nodes", "meshes", "accessors", "materials")}, []; ours = lambda n: J["materials"][J["meshes"][n["mesh"]]["primitives"][0]["material"]]["name"] == "heart-conducting"; kept = [n for n in J["nodes"] if not ours(n)]; gone = {n["extras"]["part"] for n in J["nodes"] if ours(n)} | set(conf.CONDUCTION)
def take(g, data, nodes, base, mats):
    seen, bv = {}, {}
    def acc(i):
        if i not in seen: a = dict(g["accessors"][i]); assert "bufferView" not in a; seen[i] = len(new["accessors"]); new["accessors"].append(a)
        return seen[i]
    for n in nodes:
        m = json.loads(json.dumps(g["meshes"][n["mesh"]]))
        for p in m["primitives"]:
            p["attributes"] = {k: acc(i) for k, i in p["attributes"].items()}; p["indices"] = acc(p["indices"]); p["material"] = mats[p["material"]]; d = p["extensions"]["KHR_draco_mesh_compression"]
            if d["bufferView"] not in bv: bv[d["bufferView"]] = store(g, data, g["bufferViews"][d["bufferView"]])
            d["bufferView"] = bv[d["bufferView"]]
        new["nodes"].append({**n, "mesh": len(new["meshes"])}); new["meshes"].append(m)
old = [i for i, m in enumerate(J["materials"]) if m["name"] != "heart-conducting"]; new["materials"] = [J["materials"][i] for i in old] + N["materials"]
take(J, B, kept, 0, {o: k for k, o in enumerate(old)}); take(N, C, N["nodes"], 0, {0: len(old)})
for i in J["images"]: i["bufferView"] = store(J, B, J["bufferViews"][i["bufferView"]])
J.update(new); J["bufferViews"] = views; J["scenes"][0]["nodes"] = list(range(len(new["nodes"]))); blob += b"\0" * (-len(blob) % 4); J["buffers"] = [{"byteLength": len(blob)}]
js = json.dumps(J, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4); out = struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob); open(MODEL, "wb").write(out)
D = np.load(W + "/conduction.npz"); T = json.load(open(HERE + "/tmp/parts.json")); S = json.load(open(HERE + "/measure.json")); C = conf.CONDUCTION
T = {p: x for p, x in T.items() if p not in gone} | {p: {"name": p.replace("-", " ").capitalize(), "systems": [g]} for p, g in C.items()}; json.dump(T, open(HERE + "/tmp/parts.json", "w"), indent=1)          # the names come from research/names/names.txt
S["parts"] = {p: x for p, x in S["parts"].items() if p not in gone} | {p: {"triangles": len(D[p + "|f"]), "size_mm": [round(float(x), 1) for x in np.ptp(D[p + "|v"], axis=0)]} for p in C}; S["triangles"] = sum(J["accessors"][p["indices"]]["count"] // 3 for m in J["meshes"] for p in m["primitives"]); S["bytes"] = len(out); S["conduction_mm"] = {k: v for k, v in json.load(open(W + "/conduction.json")).items() if k != "triangles"}; json.dump(S, open(HERE + "/measure.json", "w"), indent=1)
print("model.glb %.2f MB, %d triangles" % (len(out) / 1e6, S["triangles"])); r = subprocess.run(["python3", ROOT + "/models/inside/make_manifest.py", "heart"], capture_output=True, text=True); print(r.stdout, r.stderr); assert r.returncode == 0
