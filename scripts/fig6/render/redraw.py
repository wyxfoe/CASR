#!/usr/bin/env python3
"""Rebuild Fig. 6 without a GPU, model, network access, camera service or simulator."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _thread in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True

import argparse
from pathlib import Path
import re
import shutil
import tempfile

if __package__:
    from . import graphics as g, layers, plates, protocol as p, tables, webbook
else:
    import graphics as g
    import layers
    import plates
    import protocol as p
    import tables
    import webbook

HERE = Path(__file__).resolve().parent
DESTINATIONS = ("04_layers", "05_figures", "06_data/fig6")


def selected(cfg, tracks):
    p.require(set(cfg["panel_order"]) == {"a", "b", "c"} and len(cfg["panel_order"]) == 3, "Panel order")
    p.require(cfg["formats"] and set(cfg["formats"]) <= {"pdf", "png", "svg"}, "Output formats")
    p.require(isinstance(cfg["dpi"], int) and 72 <= cfg["dpi"] <= 1200, "PNG resolution")
    p.require(.7 <= cfg["font_scale"] <= 1.25 and 0 <= cfg["heat_opacity"] <= 1, "Scale or opacity")
    p.require(isinstance(cfg["annotations"], bool), "Annotation switch")
    for name in ("raw_palette", "difference_palette"):
        palette = cfg[name]
        p.require(len(palette) >= 2 and all(re.fullmatch("#[a-fA-F0-9]{6}", c) for c in palette), name)
    for color in cfg["source_colors"].values():
        p.require(re.fullmatch("#[a-fA-F0-9]{6}", color), "Invalid track colour")
    a, b, c, d = cfg["crop_xyxy"]
    p.require(all(type(i) is int for i in (a, b, c, d)) and min(a, b) >= 0 and max(c, d) <= 256
              and (c - a) == (d - b) >= 32, "Crop must be a square in the model image")
    for t in p.TIMES:
        p.require(cfg["early_reference"] in p.history(t)[:8] and cfg["late_reference"] in p.history(t)[8:],
                  "Reference frame outside the corresponding slot")
    active = [tr for tr in tracks if (not cfg["scenes"] or int(tr["scene"]) in cfg["scenes"])
              and (not cfg["tracks"] or tr["archive_key"] in cfg["tracks"])]
    p.require(active and cfg["main_track"] in {tr["archive_key"] for tr in tracks}, "No matching track")
    return active


def compatible(page):
    """Check text geometry against its physical page before exporting."""
    items = [(x, y, it) for x, y, it in page.items if it.kind == "text"]
    for ox, oy, it in items:
        x, y, label, size, bold, align = it.params
        width = g.length(label, size, bold)
        left = ox + x - width * {"start": 0, "middle": .5, "end": 1}[align]
        p.require(-.1 <= left and left + width <= page.width + .1
                  and size * .75 <= y + oy <= page.height - .2 * size, "Off-page label " + label)
    return min(round(it.params[3], 4) for _, _, it in items)


def export_layers(page, out, cfg):
    tags = {item.tag for _, _, item in page.items}
    layer_cfg = dict(cfg, dpi=min(cfg["dpi"], 300), formats=["svg", "png"])
    for label, keys in (("roi", {"roi"}), ("arrows", {"arrows"}), ("labels", {"labels"}),
                        ("grid", {"grid"}), ("changes", {"marks"})):
        if keys & tags:
            page.export(out / label, layer_cfg, tags=keys)


def reference_links(main, cfg, folder):
    for suffix in cfg["formats"]:
        src = folder / "tracks" / f"{main}.{suffix}"
        dst = folder / "fig" / f"spatiotemporal_retrieval.{suffix}"
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dst)


def execute(folder, target, cfg):
    meta, obs = tables.load(folder / "data")
    tracks = selected(cfg, meta["tracks"])
    active = {tr["archive_key"] for tr in tracks}
    main = cfg["main_track"] if cfg["main_track"] in active else tracks[0]["archive_key"]
    g.init_fonts(folder / "fonts")
    limits, peaks = p.freeze_limits(obs, cfg["limits_percent"])
    figures, out = target / "05_figures", target / "06_data" / "fig6"
    layers_dir = target / "04_layers"
    stats, gates = tables.analysis(meta, obs, out)
    p.save(out / "config.json", cfg)
    p.save(out / "scales.json", dict(limits_percent=limits, observed_max_percent=peaks,
                                     raw_transfer="sqrt(value/weight_limit)",
                                     difference_transfer="0.5 + 0.5 * value/difference_limit",
                                     heat_opacity=cfg["heat_opacity"], cohort_size=len(meta["tracks"])))
    layers.strip_scale(layers_dir, cfg, limits)
    chart = plates.paired_changes(stats["changes"], cfg)
    paths, atlas, grids, gate_pages, qc = [], [], [], [], []
    for tr in tracks:
        k = tr["archive_key"]
        photos = layers.get_photos(meta, folder / "data", cfg, k)
        page, pieces = plates.track(tr, photos, meta["roi"][k], obs, chart, cfg, limits)
        smallest = compatible(page)
        qc.append(dict(archive_key=k, width_mm=page.width * 25.4 / 72, height_mm=page.height * 25.4 / 72,
                       minimum_font_pt=smallest, images=sum(it.kind == "image" for _, _, it in page.items),
                       rectangles=sum(it.tag in ("heat", "difference") for _, _, it in page.items)))
        page.export(figures / "tracks" / k, cfg)
        atlas.append(page)
        if k == main:
            reference_links(k, cfg, figures)
            for letter, piece in pieces.items():
                piece.export(figures / "panels" / letter, cfg)
        paths.extend(layers.export_track_layers(target, k, tr, photos, obs, cfg, limits))
        export_layers(page, layers_dir / k / "annotations", cfg)
        for t in p.TIMES:
            row = obs[k, t]
            for mode in p.estimate_maps(row):
                plate = plates.grid_plate(tr, photos, row, t, mode, cfg, limits)
                compatible(plate)
                plate.export(figures / "supplement" / "grids" / k / f"t{t:03}_{mode}", cfg)
                grids.append(plate)
        gate = plates.gate_plate(tr, gates, cfg)
        if gate:
            compatible(gate)
            gate.export(figures / "supplement" / "gates" / k, cfg)
            gate_pages.append(gate)
        print(f"{k}  {len(atlas)}/{len(tracks)}", flush=True)
    paths.append(dict(panel="c", archive_key="|".join(t["archive_key"] for t in meta["tracks"]),
                      source="06_data/fig6/changes.csv", matrix="06_data/fig6/summary.csv",
                      config="07_rebuild/config.json"))
    p.write_csv(out / "panel_index.csv", paths)
    p.write_csv(out / "layout.csv", qc)
    if "pdf" in cfg["formats"]:
        g.pdf(figures / "atlas.pdf", atlas, "Cap Retrieval · Trajectory atlas")
        if grids:
            g.pdf(figures / "supplement" / "grids.pdf", grids, "Visual attention · All available readouts")
        if gate_pages:
            g.pdf(figures / "supplement" / "gates.pdf", gate_pages, "CASR · Recorded gates")
    webbook.publish(figures, out, tracks, main, stats, obs, cfg, limits)
    listing = {q.relative_to(target).as_posix(): p.sha(q)
               for q in sorted(target.rglob("*")) if q.is_file()}
    p.save(out / "manifest.json", dict(files=listing, main=main, tracks=len(atlas), grid_pages=len(grids),
                                       gate_pages=len(gate_pages), data=p.sha(folder / "data" / "index.json")))
    (out / "READY").write_text(p.sha(out / "manifest.json") + "\n", encoding="utf-8")


def render(folder, target, config):
    cfg = p.read(config)
    for name in DESTINATIONS:
        path = target / name
        p.require(not path.exists() and not path.is_symlink(), "Output exists. Choose a fresh --output directory.")
    target.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".fig6-", dir=target) as tmp:
        work = Path(tmp)
        execute(folder, work, cfg)
        for name in DESTINATIONS:
            dest = target / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            (work / name).rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "redrawn")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    render(HERE, args.output.resolve(), args.config)
    print("CPU redraw complete. Open 05_figures/index.html in the output directory.")


if __name__ == "__main__":
    main()
