"""Verify the default private drawing set, its embedded images and the saved drawing data."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from .common import (TIMES, arrays, check, cpu_only, digest, load, output_json, reference,
                     rows, safe_child)
from .contrasts import close

FIG = "spatiotemporal_retrieval"


def compact(root):
    folder, actual = root / "07_rebuild/data", Counter()
    index = folder / "index.json"
    check(digest(index) == (folder / "READY").read_text().strip(), "compact dataset seal")
    content = load(index)
    tracks = reference(root / "00_index/reference")[0]
    check(content["tracks"] == tracks, "compact trajectory identity or order")
    for path, sha in content["files"].items():
        check(sha == digest(safe_child(folder, path)), "changed drawing input")
    for tr in tracks:
        k = tr["archive_key"]
        for entry in content["images"][k].values():
            check(content["files"][entry["path"]] == digest(safe_child(root, entry["source"])) == entry["sha256"],
                  "image differs from drawing input")
            actual["unedited_drawing_images"] += 1
        for t in TIMES:
            request = content["requests"][k][str(t)]
            src = root / "02_inputs" / k / f"t{t:03}.npz"
            check(digest(src) == request["packet_sha256"], "drawing request identity")
            packet = arrays(src)
            small = arrays(safe_child(folder, request["file"]))
            for field in ("gates", "state"):
                check(np.array_equal(small[field], packet[field]), "changed motion or gate trace")
            if "rgb" in packet:
                check(np.array_equal(small["current_rgb"], packet["rgb"][-1]), "wrong current RGB")
            else:
                check("current_rgb" not in small, "unsupported current RGB")
            for mode, meta in request["blocks"].items():
                w = safe_child(root, meta["file"])
                check(digest(w.parent / "metadata.json") == meta["manifest_sha256"]
                      and meta["archive_key"] == k and int(meta["request_t"]) == t, "projection pointer")
                raw = arrays(w)
                for field in ("tau", "g_h", "g_q"):
                    name = mode + "_" + field
                    check((name in small) == (field in raw), "gate availability")
                    if field in raw:
                        check(np.array_equal(small[name], raw[field]), "changed gate value")
                for bank in ("hist", "cur", "q"):
                    for est in ("main", "tau0", "all16"):
                        name = f"{mode}_{est}_{bank}"
                        expected = bank in raw and (est != "all16" or meta["complete"])
                        check((name in small) == expected, "extra or missing mean")
                        if not expected:
                            continue
                        calls, positions = (1 if est == "tau0" else 20), (16 if est == "all16" else 4)
                        values = raw[bank][:calls, :, :positions, :]
                        avg = values.reshape(-1, values.shape[-1]).mean(0)
                        check(np.max(abs(avg - small[name].ravel())) < 1e-12, "changed attention mean")
                        actual["drawing_arrays"] += 1
    return actual


def colors(matrix, limit, palette, signed=False):
    """Use 1-D interpolation of the channels independently of the layer generator."""
    rgb = np.array([list(bytes.fromhex(x.removeprefix("#"))) for x in palette])
    ratios = matrix * 100 / limit
    index = (ratios * .5 + .5 if signed else np.sqrt(ratios)) * (len(palette) - 1)
    return np.stack([np.rint(np.interp(index, range(len(palette)), col)) for col in rgb.T], axis=-1)


def check_heat(base, overlay, layer, grid, alpha, palette):
    with Image.open(layer) as heat, Image.open(base) as bg, Image.open(overlay) as combined:
        h, w = heat.height, heat.width
        check(w == h and w in (448, 256) and bg.size == heat.size == combined.size
              and heat.mode == "RGBA" and combined.mode == "RGB", "mask format or resolution")
        pixels = np.array(heat)
        check(np.all(pixels[:, :, 3] == round(alpha * 255)), "opacity")
        blocks = pixels[:, :, :3].reshape(4, h // 4, 4, w // 4, 3)
        check(np.all(blocks == palette[:, None, :, None, :]), "rotated, rescaled or interpolated grid")
        expected = np.rint(np.array(bg, dtype=float) * (1 - pixels[:, :, 3:] / 255) +
                           pixels[:, :, :3] * (pixels[:, :, 3:] / 255)).astype(np.uint8)
        check(np.array_equal(expected, np.array(combined)), "overlay differs from source and RGBA")
    tiles = ET.parse(layer.with_suffix(".svg")).findall(".//{*}rect")
    check(len(tiles) == grid.size == 16, "noneditable heat layer")
    for i, tile in enumerate(tiles):
        r, c = divmod(i, 4)
        for name, value in zip(("x", "y", "width", "height", "opacity"),
                               (w * c / 4, h * r / 4, w / 4, h / 4, alpha), strict=True):
            close(tile.attrib[name], value, "SVG grid geometry")
        check(list(bytes.fromhex(tile.attrib["fill"][1:])) == list(palette[r, c]), "SVG cell colour")


def verify_layers(root):
    stats, found = Counter(), set()
    opts = load(root / "07_rebuild/config.json")
    scales = load(root / "06_data/fig6/scales.json")
    check(opts == load(root / "06_data/fig6/config.json") and opts["heat_opacity"] == scales["heat_opacity"] == .65,
          "not the frozen display")
    peak = {"weights": None, "difference": None}
    for row in rows(root / "06_data/fig6/panel_index.csv"):
        panel = row["panel"]
        stats["index_rows"] += 1
        for col in ("source", "config", "matrix", "heat", "overlay", "weights", "base"):
            if row[col]:
                for rel in row[col].split("|"):
                    check(safe_child(root, rel).is_file(), "panel link " + rel)
        if panel == "c":
            continue
        key = row["archive_key"]
        if row["base"]:
            file = root / row["base"]
            original = root / row["source"]
            if panel == "b_detail":
                with Image.open(original) as image, Image.open(file) as detail:
                    box = tuple(round(float(x) * image.width / 256) for x in row["crop_xyxy"].split("|"))
                    check(np.array_equal(np.array(image.crop(box)), np.array(detail)), "unmatched cap closeup")
            else:
                check(digest(file) == digest(original), "changed source photograph")
            check(key in file.parts and key in original.parts, "different trajectory image")
            stats["base_references"] += 1
        if panel in ("a", "b_detail"):
            continue
        t = int(row["request_t"])
        slot = row["slot"]
        frame = {"early": 27, "late": 43, "current": t}[slot]
        check(frame == int(row["frame"]) and (not row["base"] or
              row["base"].endswith(f"/{row['view']}_t{frame:03}.png")), "reference frame mismatch")
        check((panel == "b") == (slot == "early" and row["view"] == "agent"), "primary view")
        if row["available"] == "0":
            check(all(not row[f] for f in ("matrix", "heat", "overlay", "weights")), "fabricated fill")
            stats["unavailable_maps"] += 1
            continue
        check(row["matrix"] not in found, "duplicate layer")
        found.add(row["matrix"])
        grid = np.loadtxt(root / row["matrix"], delimiter=",")
        signed = row["mode"] == "diff"
        family = "difference" if signed else "weights"
        peak[family] = max(peak[family] or 0., float(np.max(abs(grid)) * 100))
        limit = scales["limits_percent"][family]
        palette = colors(grid, limit, opts["difference_palette" if signed else "raw_palette"], signed)
        check_heat(root / row["base"], root / row["overlay"], root / row["heat"], grid,
                   opts["heat_opacity"], palette)
        stats["layer_sets"] += 1
    for family, number in peak.items():
        close(scales["observed_max_percent"][family], number, "global maximum")
        expected = max(.5, math.ceil(number * 2) / 2) if number is not None else None
        close(scales["limits_percent"][family], expected, "global scale")
    check(found == {f.relative_to(root).as_posix() for f in (root / "06_data/fig6/matrices/main").rglob("*.csv")},
          "untraced matrix")
    return stats


def svg(path, approved):
    root = ET.parse(path).getroot()
    ids = [g.attrib["id"] for g in root.findall(".//{*}g")]
    check(ids and len(set(ids)) == len(ids), "unnamed or repeated SVG group")
    names = set()
    for el in root.iter():
        check(el.tag.split("}")[-1] not in ("script", "foreignObject", "iframe"), "active SVG content")
        for name, value in el.attrib.items():
            if name.endswith("href"):
                enc = "data:image/png;base64,"
                check(value.startswith(enc), "linked or missing SVG image")
                png = base64.b64decode(value[len(enc):], validate=True)
                sha = hashlib.sha256(png).hexdigest()
                check(sha in approved, "untracked SVG photograph " + path.name)
                names.add(sha)
    return root, len(ids), names


def pages(root):
    folder = root / "05_figures"
    data = root / "06_data/fig6"
    count = Counter()
    qa = {r["archive_key"]: r for r in rows(data / "layout.csv")}
    check(len(qa) == 13, "trajectory count")
    main = folder / "fig" / FIG
    for ext in (".svg", ".png", ".pdf"):
        check(digest(main.with_suffix(ext)) == digest(folder / "tracks" / ("T_353" + ext)), "changed main case")
    check((folder / "include.tex").read_text().strip() ==
          r"\includegraphics[width=\textwidth]{fig/spatiotemporal_retrieval.pdf}" and
          r"\label{fig:spatial_retrieval}" in (folder / "figure.tex").read_text(), "LaTeX reference")
    grid_rows = [row for row in rows(data / "panel_index.csv") if row["panel"] == "b" and row["available"] == "1"]
    nf_tracks = {row["archive_key"] for row in rows(data / "gates.csv") if row["mode"] == "NF"}
    targets = {folder / "atlas.pdf": len(qa), folder / "supplement/grids.pdf": len(grid_rows),
               folder / "supplement/gates.pdf": len(nf_tracks)}
    for item, n in targets.items():
        info = subprocess.check_output(["pdfinfo", str(item)], text=True)
        check(int(re.search(r"Pages:\s+(\d+)", info)[1]) == n, "PDF page count")
        count["atlas_pages"] += n
    # All excerpts, track pages and the main figure share the exact same saved base pixels.
    bases = {digest(p) for p in (root / "04_layers").glob("T_*/base/*.png")}
    for container in (folder, root / "04_layers"):
        for item in container.rglob("*.svg"):
            doc, groups, images = svg(item, bases)
            count["svg_files"] += 1
            count["named_groups"] += groups
            if item.parent != folder / "tracks":
                continue
            k = item.stem
            text = doc.findall(".//{*}text")
            check(text and doc.attrib["width"] == "178mm" and float(qa[k]["width_mm"]) == 178, "track width")
            smallest = min(float(t.attrib["font-size"]) for t in text)
            check(smallest >= 7 and abs(smallest - float(qa[k]["minimum_font_pt"])) < 1e-4, "track type size")
            embeds = doc.findall(".//{*}image")
            check(len(embeds) == int(qa[k]["images"]) and images <=
                  {digest(p) for p in (root / "04_layers" / k / "base").glob("*.png")}, "track image mismatch")
            tags = {g.attrib.get("data-layer") for g in doc.findall(".//{*}g")}
            check({"images", "heat", "labels", "roi", "arrows", "colorbar", "grid", "marks"} <= tags,
                  "editable layers")
            pdf = item.with_suffix(".pdf")
            extracted = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
            check(k in extracted and "CASR" in extracted and "Vision" in extracted, "PDF text")
            if sum(row["archive_key"] == k for row in grid_rows) < 9:
                check("N/A" in extracted, "missing panel must be explicit")
            info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
            w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info).groups())
            check(abs(w * 25.4 / 72 - 178) < .01 and abs(h * 25.4 / 72 - float(qa[k]["height_mm"])) < .01,
                  "physical PDF size")
            with Image.open(item.with_suffix(".png")) as im:
                check(max(abs(v - 600) for v in im.info["dpi"]) < .01
                      and im.size == (round(600 * w / 72), round(600 * h / 72)), "print resolution")
            count["trajectory_pages"] += 1
            count["page_text_elements"] += len(text)
    return count


def verify(root):
    cpu_only()
    target = root / "06_data/fig6"
    check((target / "READY").read_text().strip() == digest(target / "manifest.json"), "drawing manifest")
    manifest = load(target / "manifest.json")
    for name, value in manifest["files"].items():
        check(value == digest(safe_child(root, name)), "drawing hash " + name)
    totals = compact(root) + verify_layers(root) + pages(root)
    return dict(**totals, figure_files_checked=len(manifest["files"]), primary="T_353",
                counterexample="T_285", width_mm=178, dpi=600, camera_renders=0, model_calls=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify(args.root)
    if args.out:
        output_json(args.out, report)
    print(json.dumps(report, indent=2))
