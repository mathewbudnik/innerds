#!/usr/bin/env python3
"""Fetch one CC0 texture set or HDRI at 1k or 2k, with a SOURCE.json beside it.

  python3 tools/polyhaven_fetch.py --id marble_01 --res 1k --kind texture \
      [--maps diffuse,nor_gl,rough,disp,ao,arm] --out <ROOT>/assets/polyhaven
  python3 tools/polyhaven_fetch.py --id studio_small_08 --res 1k --kind hdri --out <ROOT>/assets/polyhaven
  python3 tools/polyhaven_fetch.py --source ambientcg --id Foil002 --res 1k --kind texture \
      --out <ROOT>/assets/ambientcg

Files go to <out>/<asset_id>/. Standard library only.

  --res      1k or 2k. Anything larger is refused (project download budget).
  --maps     Textures only. Short names: diffuse, nor_gl, rough, disp, ao, arm, metal (and nor_dx,
             spec on Poly Haven). For Poly Haven a name may also be the API key (Diffuse, Rough,
             Displacement, AO, ...) or the suffix in the file name (diff, disp, ...). A map the asset
             does not have is reported and skipped.
             Default: diffuse,nor_gl,rough,disp,ao,arm (Poly Haven); diffuse,nor_gl,rough,disp,ao,metal
             (ambientCG, which has no packed arm map).
  --format   Poly Haven: jpg, png or exr for textures; hdr or exr for HDRIs. Default: jpg for every
             texture map except displacement, which is png (16-bit); hdr for HDRIs.
             ambientCG: jpg (default) or png. Its jpg displacement is 8-bit; in the png pack that was
             checked (Metal050A) displacement and normals are 16-bit. Over the 29 materials checked
             on 2026-12-23 a png pack was a median 2.6 (1K) to 3.1 (2K) times the jpg pack, and 22
             of the 29 2K-PNG packs were over this tool's zip limit (40 x 1024 x 1024 bytes).
  --source   polyhaven (default) or ambientcg. ambientCG serves each material as one zip archive
             that also holds a .blend, .usdc, .mtlx and .tres file. This tool reads the zip in
             memory, writes out only the wanted image maps and keeps nothing else. Textures only.

Files that already exist are not downloaded again. Poly Haven downloads are checked against the size
and md5 its API gives. Poly Haven's API terms ask every client to send a User-Agent naming the
software, and the API answers 403 to Python's default one, so this script names itself.
"""
import argparse
import datetime
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

USER_AGENT = "polyhaven_fetch/1.0 (local texture and HDRI downloader script)"
MAX_FILE_BYTES = 15 * 1024 * 1024  # project budget: no single image over 15 MB (read here as 15,728,640 bytes)
MAX_ZIP_BYTES = 40 * 1024 * 1024  # ambientCG 2K-JPG packs seen so far are 6 to 31 MB
ALLOWED_RES = ("1k", "2k")
CC0 = {"licence": "CC0 1.0 Universal (public domain dedication)",
       "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/"}

PH_API = "https://api.polyhaven.com"
PH_DEFAULT_MAPS = "diffuse,nor_gl,rough,disp,ao,arm"
# What people type -> the suffix Poly Haven uses in file names.
PH_ALIASES = {
    "color": "diff", "colour": "diff", "albedo": "diff", "basecolor": "diff",
    "normal": "nor_gl", "roughness": "rough", "height": "disp",
    "metallic": "metal", "metalness": "metal", "specular": "spec",
}
PH_TYPE_OF_KIND = {"hdri": 0, "texture": 1}

ACG_API = "https://ambientcg.com/api/v3/assets"
ACG_DEFAULT_MAPS = "diffuse,nor_gl,rough,disp,ao,metal"
# What people type -> the map name in ambientCG's API.
ACG_ALIASES = {
    "diffuse": "color", "diff": "color", "colour": "color", "albedo": "color", "basecolor": "color",
    "nor_gl": "normal", "rough": "roughness", "disp": "displacement", "height": "displacement",
    "ao": "ambient-occlusion", "metal": "metalness", "metallic": "metalness",
}
# ambientCG API map name -> the suffix in the file names inside its zip.
ACG_SUFFIX = {
    "color": "Color", "normal": "NormalGL", "roughness": "Roughness", "displacement": "Displacement",
    "ambient-occlusion": "AmbientOcclusion", "metalness": "Metalness",
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=120)


def get_json(url):
    try:
        with get(url) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"error: {url} answered {e.code}: {e.read().decode('utf-8', 'replace').strip()[:200]}")


# ---------------------------------------------------------------- Poly Haven

def ph_suffix(url, asset_id, res):
    """'.../marble_01_nor_gl_1k.jpg' -> 'nor_gl' (the map suffix in the file name)."""
    name = os.path.basename(url).rsplit(".", 1)[0]
    if name.startswith(asset_id + "_"):
        name = name[len(asset_id) + 1:]
    if name.endswith("_" + res):
        name = name[: -len(res) - 1]
    return name.lower()


def ph_pick_texture_files(files, asset_id, res, wanted, fmt):
    """Return ([(map_key, format, entry)] for the wanted maps, names not found, map keys the asset has)."""
    by_name = {}  # lower-case API key and file-name suffix -> API key
    suffix = {}  # API key -> file-name suffix
    for key, by_res in files.items():
        if key in ("blend", "gltf", "mtlx") or res not in by_res:
            continue
        suffix[key] = ph_suffix(next(iter(by_res[res].values()))["url"], asset_id, res)
        by_name[key.lower()] = by_name[suffix[key]] = key
    picked, missing = {}, []
    for name in wanted:
        key = by_name.get(name) or by_name.get(PH_ALIASES.get(name))
        if key is None:
            missing.append(name)
            continue
        formats = files[key][res]
        f = fmt or ("png" if suffix[key] == "disp" else "jpg")
        if f not in formats:
            sys.exit(f"error: map {key} of {asset_id} has no {f} at {res} (has: {', '.join(formats)})")
        picked[key] = (key, f, formats[f])
    return list(picked.values()), missing, sorted(suffix)


def ph_download(entry, dest):
    """Download entry['url'] to dest unless it exists. Returns 'downloaded' or 'exists'."""
    if os.path.exists(dest):
        return "exists"
    part = dest + ".part"
    md5 = hashlib.md5()
    with get(entry["url"]) as r, open(part, "wb") as out:
        while chunk := r.read(1 << 16):
            md5.update(chunk)
            out.write(chunk)
    size = os.path.getsize(part)
    if size != entry["size"] or md5.hexdigest() != entry["md5"]:
        os.remove(part)
        sys.exit(f"error: {os.path.basename(dest)} did not match the API's size/md5 "
                 f"(got {size} bytes, {md5.hexdigest()}; expected {entry['size']}, {entry['md5']})")
    os.replace(part, dest)
    return "downloaded"


def polyhaven(a, res, folder):
    formats_for_kind = ("hdr", "exr") if a.kind == "hdri" else ("jpg", "png", "exr")
    if a.format and a.format not in formats_for_kind:
        sys.exit(f"error: --format {a.format} does not apply to --kind {a.kind} (use {' or '.join(formats_for_kind)})")
    info = get_json(f"{PH_API}/info/{a.id}")
    if info.get("type") != PH_TYPE_OF_KIND[a.kind]:
        actual = {0: "hdri", 1: "texture", 2: "model"}.get(info.get("type"), info.get("type"))
        sys.exit(f"error: {a.id} is a {actual} on Poly Haven, not a {a.kind}")
    files = get_json(f"{PH_API}/files/{a.id}")

    notes = []
    if a.kind == "hdri":
        by_res = files["hdri"]
        fmt = a.format or "hdr"
        if res not in by_res or fmt not in by_res[res]:
            sys.exit(f"error: {a.id} has no {fmt} at {res} (resolutions: {', '.join(by_res)})")
        picked = [("hdri", fmt, by_res[res][fmt])]
        notes.append("Equirectangular HDRI, linear radiance.")
        for key, label in (("whitebalance", "White balance (K)"), ("evs_cap", "EVs captured"), ("coords", "GPS")):
            if info.get(key) is not None:
                notes.append(f"{label}: {info[key]}.")
    else:
        wanted = [m.strip().lower() for m in (a.maps or PH_DEFAULT_MAPS).split(",") if m.strip()]
        picked, missing, available = ph_pick_texture_files(files, a.id, res, wanted, a.format)
        if missing:
            print(f"note: {a.id} has no map named {', '.join(missing)} at {res}; it has: {', '.join(available)}")
        if not picked:
            sys.exit("error: none of the requested maps exist for this asset")
        if info.get("dimensions"):
            notes.append("Real-world size of one tile (mm): " + " x ".join(f"{d:g}" for d in info["dimensions"]) + ".")
        notes.append("nor_gl is the normal map in OpenGL format; arm packs AO, roughness, metal in R, G, B.")
    notes.append(f"Source maximum resolution {info.get('max_resolution')}. Category: {info.get('category')}.")
    notes.append("Licence statement: https://polyhaven.com/license")

    for key, fmt, entry in picked:
        if entry["size"] > MAX_FILE_BYTES:
            sys.exit(f"refused: {os.path.basename(entry['url'])} is {entry['size']} bytes, "
                     f"over the {MAX_FILE_BYTES} byte budget")
    os.makedirs(folder, exist_ok=True)
    records = []
    for key, fmt, entry in picked:
        name = os.path.basename(entry["url"])
        status = ph_download(entry, os.path.join(folder, name))
        print(f"{status:10s} {name}  ({entry['size']} bytes, {key})")
        records.append({"file": name, "map": key, "format": fmt, "download_url": entry["url"],
                        "bytes": entry["size"], "md5": entry["md5"]})
        if status == "downloaded":
            time.sleep(0.5)  # be gentle with the file server

    title = info.get("name", a.id)
    return {
        "page_url": f"https://polyhaven.com/a/{a.id}",
        "title": title,
        "author": ", ".join(f"{name} ({role})" for name, role in info.get("authors", {}).items()),
        "credit_line": f"\"{title}\" by {', '.join(info.get('authors', {})) or 'Poly Haven'}, "
                       f"Poly Haven (polyhaven.com/a/{a.id}), CC0. Credit is not required.",
        "notes": " ".join(notes),
    }, records


# ----------------------------------------------------------------- ambientCG

def ambientcg(a, res, folder):
    if a.kind != "texture":
        sys.exit("error: --source ambientcg fetches textures only")
    if a.format not in (None, "jpg", "png"):
        sys.exit("error: --source ambientcg has jpg and png packs only")
    ext = a.format or "jpg"
    query = urllib.parse.urlencode({"id": a.id, "include": "type,title,maps,dimensions,technique,downloads"})
    found = get_json(f"{ACG_API}?{query}")["assets"]
    if not found:
        sys.exit(f"error: ambientCG has no asset with id {a.id}")
    asset = found[0]
    if asset["type"] != "material":
        sys.exit(f"error: {a.id} is a {asset['type']} on ambientCG, not a PBR material")
    pack = f"{res.upper()}-{ext.upper()}"
    download = next((d for d in asset["downloads"] if d["attributes"] == pack and d["extension"] == "zip"), None)
    if download is None:
        sys.exit(f"error: {a.id} has no {pack} zip (has: {', '.join(d['attributes'] for d in asset['downloads'])})")

    wanted, missing = [], []
    for name in [m.strip().lower() for m in (a.maps or ACG_DEFAULT_MAPS).split(",") if m.strip()]:
        api_name = ACG_ALIASES.get(name, name)
        if api_name in asset["maps"] and api_name in ACG_SUFFIX:
            wanted.append(api_name)
        else:
            missing.append(name)
    if missing:
        print(f"note: {a.id} has no map named {', '.join(missing)}; it has: {', '.join(asset['maps'])}")
    if not wanted:
        sys.exit("error: none of the requested maps exist for this asset")
    names = {m: f"{asset['id']}_{pack}_{ACG_SUFFIX[m]}.{ext}" for m in wanted}

    fetch = not all(os.path.exists(os.path.join(folder, n)) for n in names.values())
    if fetch and download["size"] > MAX_ZIP_BYTES:
        sys.exit(f"refused: the {pack} zip of {a.id} is {download['size']} bytes, over the {MAX_ZIP_BYTES} byte limit")
    os.makedirs(folder, exist_ok=True)
    if fetch:
        with get(download["url"]) as r:
            data = r.read()
            expected_sha1 = r.headers.get("x-bz-content-sha1")
        if expected_sha1 and hashlib.sha1(data).hexdigest() != expected_sha1:
            sys.exit(f"error: the zip of {a.id} did not match the sha1 its server sent")
        archive = zipfile.ZipFile(io.BytesIO(data))
        members = {os.path.basename(i.filename): i for i in archive.infolist() if not i.is_dir()}

    records = []
    for m, name in names.items():
        dest = os.path.join(folder, name)
        status = "exists"
        if not os.path.exists(dest):
            member = members.get(name)
            if member is None:
                print(f"note: {name} is not in the zip (it holds: {', '.join(sorted(members))})")
                continue
            if member.file_size > MAX_FILE_BYTES:
                sys.exit(f"refused: {name} is {member.file_size} bytes, over the {MAX_FILE_BYTES} byte budget")
            with open(dest + ".part", "wb") as out:
                out.write(archive.read(member))  # zipfile checks the member's CRC
            os.replace(dest + ".part", dest)
            status = "unpacked"
        size = os.path.getsize(dest)
        print(f"{status:10s} {name}  ({size} bytes, {m})")
        records.append({"file": name, "map": m, "format": ext, "download_url": download["url"], "bytes": size})

    notes = ["Only the listed maps were unpacked from the source's zip packs; everything else in a pack "
             "(it also carries a .blend, .usdc, .mtlx and .tres file) was discarded."]
    dim = asset.get("dimensions") or {}
    if dim.get("width") and dim.get("height"):
        notes.append(f"Real-world size of one tile, approximate (cm): {dim['width']:g} x {dim['height']:g}.")
    else:
        notes.append("Real-world size not stated by the source.")
    notes.append(f"NormalGL is the normal map in OpenGL format. Technique: {asset.get('technique')}.")
    notes.append("Licence statement: https://docs.ambientcg.com/license/")
    title = asset.get("title", a.id)
    return {
        "page_url": f"https://ambientcg.com/a/{asset['id']}",
        "title": title,
        "author": "ambientCG (Lennart Demes)",
        "credit_line": f"Created using {title} from ambientCG.com, licensed under the Creative Commons "
                       "CC0 1.0 Universal License. Credit is not required.",
        "notes": " ".join(notes),
    }, records


# ---------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="Fetch one CC0 texture set or HDRI at 1k or 2k.")
    p.add_argument("--id", required=True, help="asset id, e.g. marble_01 (Poly Haven) or Foil002 (ambientCG)")
    p.add_argument("--res", required=True, help="1k or 2k")
    p.add_argument("--kind", required=True, choices=("texture", "hdri"))
    p.add_argument("--maps", help=f"textures only, default {PH_DEFAULT_MAPS}")
    p.add_argument("--format", choices=("jpg", "png", "exr", "hdr"), help="override the default file format")
    p.add_argument("--source", choices=("polyhaven", "ambientcg"), default="polyhaven")
    p.add_argument("--out", required=True, help="library folder, e.g. <ROOT>/assets/polyhaven")
    a = p.parse_args()

    res = a.res.lower()
    if res not in ALLOWED_RES:
        sys.exit(f"refused: --res {a.res} is not allowed; this project downloads 1k or 2k only")

    folder = os.path.join(a.out, a.id)
    described, records = (ambientcg if a.source == "ambientcg" else polyhaven)(a, res, folder)

    # Keep the records of files fetched by earlier runs that are still in the folder.
    source_path = os.path.join(folder, "SOURCE.json")
    if os.path.exists(source_path):
        with open(source_path) as f:
            old = json.load(f).get("files", [])
        names = {r["file"] for r in records}
        records += [r for r in old if r["file"] not in names and os.path.exists(os.path.join(folder, r["file"]))]
    records.sort(key=lambda r: r["file"])

    source = {
        "file": [r["file"] for r in records],
        "download_url": [r["download_url"] for r in records],
        "page_url": described["page_url"],
        "title": described["title"],
        "author": described["author"],
        **CC0,
        "credit_line": described["credit_line"],
        "retrieved": datetime.date.today().isoformat(),
        "bytes": sum(r["bytes"] for r in records),
        "notes": described["notes"],
        "asset_id": a.id,
        "library": a.source,
        "kind": a.kind,
        "files": records,
    }
    with open(source_path, "w") as f:
        json.dump(source, f, indent=2)
        f.write("\n")
    print(f"wrote {source_path}")


if __name__ == "__main__":
    main()
