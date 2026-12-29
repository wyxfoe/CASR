"""Lay out the audited JPEGs at native aspect ratio with editable type and rules."""
from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image

from adaptive_audit.core import check
from .common import checked, hashes, keyed, seal, table
from .fr3 import EP, PICKS, STREAMS

W, H = 528, 516  # points
INK, GREY, TEAL = "#162734", "#415767", "#00695e"
HEADERS = ("Cap", "Draw", "Dispense", "Gauze")


def layout(fig, rows, paths):
    def text(x, y, s, size=7.4, color=INK, weight="normal", align="left"):
        fig.text(x/W, 1-y/H, s, fontsize=size, color=color, fontweight=weight,
                 horizontalalignment=align, verticalalignment="center")

    def rule(left, right, y, color, width):
        from matplotlib.lines import Line2D
        fig.add_artist(Line2D([left/W, right/W], [1-y/H]*2, color=color, lw=width,
                              solid_capstyle="butt", transform=fig.transFigure))

    def image(path, x, y, w):
        with Image.open(path) as im:
            h = w*im.height/im.width
            ax = fig.add_axes((x/W, 1-(y+h)/H, w/W, h/H), label=path.stem)
            ax.set_axis_off()
            ax.imshow(im, interpolation="none", gid=path.stem)

    text(8, 12, "FR3 expert demonstration", 12.5, INK, "bold")
    text(W-8, 12, "ep195   /   Validation   /   One continuous recording", 8.3, GREY, align="right")
    for band in range(2):
        y = 23 + 231*band
        for label, center in (("Front", 62.25), ("High", 120.75), ("Pads", 181.5)):
            text(18, y+center, label, 7.5, GREY, "bold", "center")
        text(18, y+192, "L   R", 7, GREY, align="center")
        for col in range(2):
            section = 2*band + col
            x = 35 + col*247
            group = rows[3*section:3*section+3]
            rule(x, x+234, y, TEAL, 1.3)
            text(x, y+9, "ABCD"[section], 9, TEAL, "bold")
            text(x+13, y+9, HEADERS[section], 9.5, INK, "bold")
            limits = f"Frames {group[0]['start']}–{int(group[0]['stop'])-1}"
            text(x+234, y+9, limits, 7.2, GREY, align="right")
            for j, row in enumerate(group):
                left, t = x+79*j, row["frame"]
                text(left+38, y+25, row["label"], 7.6, INK, "bold", "center")
                image(paths[t, "cam_front"], left, y+33.75, 76)
                image(paths[t, "cam_high"], left, y+92.25, 76)
                image(paths[t, "tactile_left"], left, y+150.75, 37.5)
                image(paths[t, "tactile_right"], left+38.5, y+150.75, 37.5)
                clock = f"f{t}   {float(row['source_elapsed_s']):.2f} s"
                text(left+38, y+223, clock, 7.4, INK, align="center")
    rule(8, W-8, H-31, "#9cabb3", .6)
    text(8, H-21, "Each column uses one frame index for both cameras and both fingertips. "
         "Times are measured from frame 0.", 7.3, GREY)
    text(8, H-10, "The gauze changes color. Individual drops and fluid volume are unverified. "
         "The panels show expert actions only.", 7.3, GREY)


def save_svg(fig, output, paths):
    """Embed each original JPEG under its own ID. Keep text and rules as vectors."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None})
    svg = ElementTree.fromstring(buffer.getvalue())
    originals = {path.stem: path for path in paths.values()}
    href = "{http://www.w3.org/1999/xlink}href"
    for item in svg.findall(".//{*}image"):
        path = originals.pop(item.get("id"))
        # Verify native dimensions and orientation before reusing the JPEG bytes.
        raster = base64.b64decode(item.get(href).split(",", 1)[1])
        with Image.open(io.BytesIO(raster)) as rendered, Image.open(path) as original:
            check(rendered.size == original.size and
                  rendered.convert("RGB").tobytes() == original.tobytes(), "changed source pixels")
        item.set(href, "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode())
    check(not originals and svg.findall(".//{*}text"), "incomplete or uneditable SVG")
    ElementTree.register_namespace("", "http://www.w3.org/2000/svg")
    ElementTree.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    with output.open("xb") as stream:
        ElementTree.ElementTree(svg).write(stream, encoding="utf-8", xml_declaration=True)


def render(source, out=None):
    import matplotlib as mpl
    from matplotlib.figure import Figure

    out = source if out is None else out
    rows = table(source / "fr3_keyframes.csv")
    check([(r["episode"], r["split"], int(r["frame"])) for r in rows] ==
          [(EP, "val", t) for t, _, _ in PICKS], "wrong episode or frame order")
    files = keyed(table(source / "fr3_media.csv"), "frame", "stream")
    paths = {}
    for row in rows:
        for stream in STREAMS:
            key = row["frame"], stream
            item = files.pop(key)
            file = f"images/{EP}_{int(key[0]):04d}_{stream}.jpg"
            check(item["episode"] == EP and item["file"] == file, "wrong stream or frame")
            paths[key] = checked(source / file, item["sha256"])
    check(not files, "unused media")
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": EP, "pdf.fonttype": 42,
                         "image.composite_image": False, "font.family": "DejaVu Sans"}):
        fig = Figure(figsize=(W/72, H/72), facecolor="white")
        layout(fig, rows, paths)
        save_svg(fig, out / "fr3_ep195.svg", paths)
        for ext, meta in (("pdf", {"CreationDate": None}), ("png", {})):
            path = out / f"fr3_ep195.{ext}"
            with path.open("xb") as stream:
                fig.savefig(stream, format=ext, dpi=300, metadata=meta)
        fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    digest = hashes(args.source / "READY")["SHA256SUMS"]
    manifest = hashes(checked(args.source / "SHA256SUMS", digest))
    for name in ("fr3_keyframes.csv", "fr3_media.csv"):
        checked(args.source / name, manifest[name])
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    render(args.source, args.out)
    seal(args.out)
