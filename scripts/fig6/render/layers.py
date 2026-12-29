"""Traceable photographic bases, discrete vector grids and editable overlays."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import graphics as g, protocol as p
else:
    import graphics as g
    import protocol as p


@dataclass
class Photo:
    png: bytes
    quality: str
    source: str
    wh: tuple
    bounds: tuple

    def point(self, xy):
        a, b, c, d = self.bounds
        return (xy[0] - a) / (c - a), (xy[1] - b) / (d - b)


def photo(folder, item, crop=(0, 0, 256, 256)):
    """Crop source pixels only on their edges. Preserve the actual mapped footprint."""
    if not item:
        return None
    w, h = item["width"], item["height"]
    raw = (folder / item["path"]).read_bytes()
    if list(crop) == [0, 0, 256, 256]:
        return Photo(raw, item["quality"], item["source"], (w, h), crop)
    dims = (w, h, w, h)
    box = tuple(round(i * dim / 256) for i, dim in zip(crop, dims, strict=True))
    bounds = tuple(256 * i / dim for i, dim in zip(box, dims, strict=True))
    img = g.open_png(raw).crop(box)
    return Photo(g.as_png(img), item["quality"], item["source"], img.size, bounds)


def annotations(roi, view, frame):
    return {kind: item for kind, item in roi.get(view, {}).get(f"t{frame:03}", {}).items()
            if item.get("visible") is True and item.get("center_xy") is not None}


def detail_crop(annotations):
    if not annotations:
        return None
    centers = np.asarray([v["center_xy"] for v in annotations.values()])
    lo, hi = centers.min(0), centers.max(0)
    span = min(256, max(56, 4 * math.ceil((max(hi - lo) + 34) / 4)))
    x, y = np.clip(np.rint((hi + lo - span) / 2), 0, 256 - span).astype(int)
    return [int(x), int(y), int(x + span), int(y + span)]


def get_photos(meta, data, cfg, k):
    images = meta["images"][k]
    early, late = cfg["early_reference"], cfg["late_reference"]
    photos = {}
    for t in (*p.TIMES, early, late):
        for view in p.VIEWS if t in p.TIMES else p.CAMERAS:
            crop = cfg["crop_xyxy"] if view in p.CAMERAS else [0, 0, 256, 256]
            item = images.get(f"{view}_{t}")
            photos[view, t] = photo(data, item, crop)
    marked = annotations(meta["roi"][k], "agent", early)
    crop = detail_crop(marked)
    photos["detail", early] = (photo(data, images.get(f"agent_{early}"), crop) if crop else None)
    return photos


def background(page, raw, x, y, w, h):
    if not raw:
        page.rect(x, y, w, h, g.PALE)
        page.text(x + w / 2, y + h / 2 + 2.4, "N/A", 7.5, g.MUTED, align="middle")
        return
    sw, sh = raw.wh
    factor = min(w / sw, h / sh)
    fw, fh = sw * factor, sh * factor
    page.image(raw.png, x + (w - fw) / 2, y + (h - fh) / 2, fw, fh)


def map_color(value, signed, cfg, limits):
    if signed:
        return g.gradient(cfg["difference_palette"], .5 + .5 * value * 100 / limits["difference"])
    return g.gradient(cfg["raw_palette"], math.sqrt(max(0.0, value * 100 / limits["weights"])))


def tiles(raw, grid, signed, cfg, limits):
    """Cell edges from model coordinates, row-major and never inverted."""
    coords = raw or Photo(b"", "", "", (256, 256), cfg["crop_xyxy"])
    for (row, col), v in np.ndenumerate(grid):
        x1, y1 = coords.point((col * 64, row * 64))
        x2, y2 = coords.point(((col + 1) * 64, (row + 1) * 64))
        a, b, c, d = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
        if a < c and b < d:
            yield a, b, c, d, map_color(v, signed, cfg, limits)


def heat(page, raw, grid, signed, cfg, limits, x, y, side, *, outlines=True):
    if raw:
        page.image(raw.png, x, y, side, side)
    cells = list(tiles(raw, grid, signed, cfg, limits))
    for a, b, c, d, fill in cells:
        page.rect(x + a * side, y + b * side, (c - a) * side, (d - b) * side, fill,
                  alpha=cfg["heat_opacity"], tag="difference" if signed else "heat")
    if outlines:
        for a, b, c, d, _ in cells:
            page.rect(x + a * side, y + b * side, (c - a) * side, (d - b) * side,
                      None, g.PAPER, width=.23, alpha=.7, tag="grid")
        page.rect(x, y, side, side, None, g.RULE, width=.3, tag="grid")


def colorbar(page, signed, cfg, limits, x, y, width):
    hi = limits["difference" if signed else "weights"]
    title = "Cell difference (pp)" if signed else "Cell weight (%, √ scale)"
    page.text(x, y, title, 8, bold=True, max_w=width)
    if hi is None:
        page.text(x, y + 12, "N/A", 8, g.MUTED)
        return
    for i in range(100):
        f = i / 99
        val = hi / 100 * ((2 * f - 1) if signed else f * f)
        # Opaque overlap avoids seams between adjacent shapes in PDF/SVG readers.
        # Draw left to right and stop the last two spans exactly at the bar edge.
        page.rect(x + width * i / 100, y + 5, width * min(2, 100 - i) / 100, 7,
                  map_color(val, signed, cfg, limits), tag="colorbar")
    ticks = [(0, -hi), (.5, 0), (1, hi)] if signed else [(0, 0), (.5, hi / 4), (1, hi)]
    for (f, val), align in zip(ticks, ("start", "middle", "end"), strict=True):
        page.line(x + f * width, y + 12, x + f * width, y + 14, g.INK, .45)
        page.text(x + f * width, y + 22, f"{val:g}".replace("-", "−"), 7.3, g.MUTED, align=align)


def marker(page, kind, u, v, r, tag="roi"):
    ink = "#062b46" if kind == "target" else "#b94904"
    for stroke, width in ((g.PAPER, 2.7), (ink, 1.25)):
        if kind == "target":
            page.circle(u, v, r, None, stroke, width=width, tag=tag)
        else:
            page.pathline([(u, v - r), (u + r, v), (u, v + r), (u - r, v), (u, v - r)],
                          stroke, width, tag=tag)


def mark_caps(page, raw, roi, frame, x, y, side, *, arrows=True):
    if not raw:
        return
    points = annotations(roi, "agent", frame)
    for name, item in points.items():
        a, b = raw.point(item["center_xy"])
        if not (0 <= a <= 1 and 0 <= b <= 1):
            continue
        u, v = x + a * side, y + b * side
        radius = max(3.0, min(side * .14, .72 * item["expected_diameter_px"] * side /
                              (raw.bounds[2] - raw.bounds[0])))
        if arrows:
            direction = 1 if a < .5 else -1
            dest = u - direction * (radius + 2)
            start = max(x + 1, min(x + side - 1, u - direction * (radius + 13)))
            if abs(start - dest) >= 4:
                page.line(start, v, dest, v, g.PAPER, 2.1, tag="arrows")
                page.line(start, v, dest, v, g.INK, .9, tag="arrows")
                page.pathline([(dest - 3 * direction, v - 2), (dest, v), (dest - 3 * direction, v + 2)],
                              g.INK, 1.0, tag="arrows")
        marker(page, name, u, v, radius)


def get_ref(cfg, t, slot):
    return t if slot == "current" else cfg[slot + "_reference"]


def strip_scale(out, cfg, limits):
    for signed in (False, True):
        name = "difference" if signed else "weights"
        if limits[name] is not None:
            page = g.Page(name, 130, 40, cfg["font_scale"])
            colorbar(page, signed, cfg, limits, 6, 10, 118)
            page.export(out / "scales" / name, cfg)


def layer_grid(folder, name, raw, grid, signed, cfg, limits):
    """Native-size transparent RGBA overlay plus an SVG with editable rectangular cells."""
    w, h = raw.wh if raw else (256, 256)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for a, b, c, d, fill in tiles(raw, grid, signed, cfg, limits):
        draw.rectangle((round(w * a), round(h * b), round(w * c) - 1, round(h * d) - 1),
                       fill=(*g.color(fill), round(255 * cfg["heat_opacity"])))
    img.save(folder / (name + "_heat.png"), compress_level=3)
    if raw:
        base = g.open_png(raw.png).convert("RGBA")
        Image.alpha_composite(base, img).convert("RGB").save(folder / (name + "_overlay.png"), compress_level=3)
    page = g.Page(name, w, h)
    heat(page, raw, grid, signed, cfg, limits, 0, 0, w, outlines=False)
    tag = "difference" if signed else "heat"
    page.svg(folder / (name + "_heat.svg"), {tag})


def export_track_layers(out, k, tr, photos, observations, cfg, limits):
    """Each camera-time cell names its source image, numeric matrix and configuration."""
    root = out / "04_layers" / k
    raw_dir = root / "base"
    raw_dir.mkdir(parents=True)
    bases = {}
    for (view, frame), raw in photos.items():
        if not raw:
            continue
        file = raw_dir / f"{view}_t{frame:03}.png"
        file.write_bytes(raw.png)
        bases[view, frame] = file.relative_to(out).as_posix()
    paths = []
    for t in p.TIMES:
        obs = observations[k, t]
        for mode in p.ROWS:
            bank = p.estimate_maps(obs).get(mode)
            block = obs["blocks"].get(mode)
            if mode == "diff":
                blocks = [obs["blocks"][m] for m in ("NF", "V")] if bank else []
            else:
                blocks = [block] if block else []
            for view in p.CAMERAS:
                for slot in p.SLOTS:
                    name = f"t{t:03}_{mode}_{view}_{slot}"
                    ref = get_ref(cfg, t, slot)
                    raw = photos[view, ref]
                    if bank:
                        memory, ix = p.map_key(view, slot)
                        maps = root / "maps"
                        maps.mkdir(exist_ok=True)
                        layer_grid(maps, name, raw, bank[memory][ix], mode == "diff", cfg, limits)
                    base = f"04_layers/{k}/maps/{name}"
                    paths.append(dict(
                        panel="b" if (view, slot) == ("agent", "early") else "supplement",
                        archive_key=k, scene=tr["scene"], train_seed=tr["train_seed"],
                        source_mode=tr["source_mode"], request_t=t, mode=mode, view=view, slot=slot,
                        frame=ref, job_id="|".join(b["job_id"] for b in blocks),
                        source=raw.source if raw else None, quality=raw.quality if raw else None,
                        crop_xyxy="|".join(map(str, raw.bounds)) if raw else None,
                        base=bases.get((view, ref)), status=obs["status"], available=int(bool(bank)),
                        weights="|".join(b["file"] for b in blocks),
                        matrix=f"06_data/fig6/matrices/main/{k}/{name}.csv" if bank else None,
                        heat=base + "_heat.png" if bank else None,
                        overlay=base + "_overlay.png" if bank and raw else None,
                        config="07_rebuild/config.json"))
    for (view, frame), raw in photos.items():
        if view == "detail" or frame in p.TIMES or (frame == cfg["early_reference"] and view == "agent"):
            paths.append(dict(panel="a" if view != "detail" else "b_detail", archive_key=k,
                              scene=tr["scene"], train_seed=tr["train_seed"], source_mode=tr["source_mode"],
                              view=view, frame=frame, source=raw.source if raw else None,
                              quality=raw.quality if raw else None, base=bases.get((view, frame)),
                              crop_xyxy="|".join(map(str, raw.bounds)) if raw else None,
                              available=int(raw is not None), config="07_rebuild/config.json"))
    return paths
