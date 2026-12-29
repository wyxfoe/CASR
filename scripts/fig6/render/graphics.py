"""One point-based layout for editable SVG, subset-font PDF and high-DPI PNG."""
from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from html import escape
import io
import re

from PIL import Image, ImageColor, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

W = 178 * 72 / 25.4
INK = "#152e42"
MUTED = "#465e73"
ACCENT = "#006e74"
RULE = "#b5c7d2"
PAPER = "#ffffff"
PALE = "#f1f5f7"
FONT = {False: "Lato-Regular", True: "Lato-Bold"}


def init_fonts(directory):
    for name in FONT.values():
        pdfmetrics.registerFont(TTFont(name, str(directory / (name + ".ttf"))))
    _pil_font.cache_clear()


@lru_cache(maxsize=256)
def _pil_font(name, size):
    file = pdfmetrics.getFont(name).face.filename
    return ImageFont.truetype(file, size, layout_engine=ImageFont.LAYOUT_BASIC)


def length(text, size, bold=False):
    return pdfmetrics.stringWidth(text, FONT[bold], size)


def fmt(v):
    return f"{float(v):.5f}".rstrip("0").rstrip(".") or "0"


def color(hexvalue):
    return ImageColor.getrgb(hexvalue)


def gradient(palette, fraction):
    """Common interpolation in sRGB. No panel-dependent normalisation."""
    step = max(0.0, min(1.0, fraction)) * (len(palette) - 1)
    i = min(len(palette) - 2, int(step))
    a, b = color(palette[i]), color(palette[i + 1])
    parts = (round(x + (y - x) * (step - i)) for x, y in zip(a, b, strict=True))
    return "#" + "".join(f"{v:02x}" for v in parts)


def as_png(image):
    data = io.BytesIO()
    image.save(data, format="PNG", compress_level=3)
    return data.getvalue()


def open_png(data):
    with Image.open(io.BytesIO(data)) as img:
        return img.convert("RGB")


@dataclass(frozen=True)
class Item:
    group: tuple
    tag: str
    kind: str
    params: tuple
    fill: str | None
    stroke: str | None
    width: float
    alpha: float


class Page:
    def __init__(self, name, width, height, scale=1.0, title=""):
        self.name = name
        self.title = title or name
        self.width, self.height, self.scale = width, height, scale
        self.path = []
        self.items = []

    @contextmanager
    def group(self, *parts):
        start = len(self.path)
        self.path.extend(str(x) for x in parts)
        try:
            yield
        finally:
            del self.path[start:]

    def _add(self, kind, tag, params, fill=None, stroke=None, width=0, alpha=1.0):
        self.items.append((0.0, 0.0, Item(tuple(self.path), tag, kind, params, fill, stroke, width, alpha)))

    def place(self, other, x, y):
        for dx, dy, item in other.items:
            self.items.append((dx + x, dy + y, item))

    def rect(self, x, y, w, h, fill, stroke=None, width=0.45, alpha=1.0, tag="rules"):
        self._add("rect", tag, (x, y, w, h), fill, stroke, width, alpha)

    def circle(self, x, y, r, fill, stroke=None, width=.5, alpha=1.0, tag="marks"):
        self._add("circle", tag, (x, y, r), fill, stroke, width, alpha)

    def pathline(self, pts, stroke, width=.6, fill=None, alpha=1.0, tag="marks"):
        self._add("path", tag, tuple(pts), fill, stroke, width, alpha)

    def line(self, x, y, x2, y2, stroke=RULE, width=.45, alpha=1.0, tag="rules"):
        self.pathline(((x, y), (x2, y2)), stroke, width, alpha=alpha, tag=tag)

    def text(self, x, y, text, size=8, fill=INK, bold=False, align="start", max_w=None, tag="labels"):
        if not text:
            return
        text = str(text)
        size *= self.scale
        if max_w and length(text, size, bold) > max_w:
            size *= max_w / length(text, size, bold)
        self._add("text", tag, (x, y, text, size, bool(bold), align), fill)

    def image(self, data, x, y, w, h, tag="images"):
        self._add("image", tag, (x, y, w, h, data))

    def selected(self, tags):
        for ox, oy, item in self.items:
            if tags is None or item.tag in tags:
                yield ox, oy, item

    def svg(self, file, tags=None):
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{fmt(self.width * 25.4 / 72)}mm" height="{fmt(self.height * 25.4 / 72)}mm" '
            f'viewBox="0 0 {fmt(self.width)} {fmt(self.height)}">',
            f'<title>{escape(self.title)}</title>',
        ]
        if tags is None:
            lines.append('<rect id="paper" width="100%" height="100%" fill="#ffffff"/>')
        active = None
        sequence = {}
        for ox, oy, item in self.selected(tags):
            key = (ox, oy, item.group, item.tag)
            if active != key:
                if active is not None:
                    lines.append("</g>")
                name = re.sub(r"[^A-Za-z0-9_.-]", "-", "--".join((self.name, *item.group, item.tag)))
                sequence[name] = sequence.get(name, 0) + 1
                lines.append(f'<g id="{name}-{sequence[name]}" data-layer="{item.tag}" '
                             f'transform="translate({fmt(ox)} {fmt(oy)})">')
                active = key
            vals, kind = item.params, item.kind
            style = f'fill="{item.fill or "none"}"'
            if item.stroke:
                style += f' stroke="{item.stroke}" stroke-width="{fmt(item.width)}" stroke-linejoin="round"'
            if item.alpha < 1:
                style += f' opacity="{fmt(item.alpha)}"'
            if kind in ("rect", "image"):
                x, y, w, h = map(fmt, vals[:4])
                coords = f'x="{x}" y="{y}" width="{w}" height="{h}"'
                if kind == "rect":
                    lines.append(f'<rect {coords} {style}/>')
                else:
                    uri = base64.b64encode(vals[4]).decode("ascii")
                    lines.append(f'<image {coords} preserveAspectRatio="none" '
                                 f'xlink:href="data:image/png;base64,{uri}"/>')
            elif kind == "circle":
                x, y, r = map(fmt, vals)
                lines.append(f'<circle cx="{x}" cy="{y}" r="{r}" {style}/>')
            elif kind == "path":
                pts = " ".join(f"{fmt(x)},{fmt(y)}" for x, y in vals)
                lines.append(f'<polyline points="{pts}" {style}/>')
            elif kind == "text":
                x, y, txt, size, bold, align = vals
                lines.append(f'<text x="{fmt(x)}" y="{fmt(y)}" text-anchor="{align}" '
                             f'font-family="Lato, Arial, sans-serif" font-size="{fmt(size)}" '
                             f'font-weight="{700 if bold else 400}" {style}>{escape(txt)}</text>')
        if active is not None:
            lines.append("</g>")
        lines.append("</svg>")
        file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def paint_pdf(self, doc):
        doc.setPageSize((self.width, self.height))
        for ox, oy, item in self.items:
            doc.saveState()
            doc.translate(ox, self.height - oy)
            if item.fill:
                doc.setFillColorRGB(*(x / 255 for x in color(item.fill)))
                doc.setFillAlpha(item.alpha)
            if item.stroke:
                doc.setStrokeColorRGB(*(x / 255 for x in color(item.stroke)))
                doc.setStrokeAlpha(item.alpha)
                doc.setLineWidth(item.width)
                doc.setLineJoin(1)
            style = dict(stroke=int(bool(item.stroke)), fill=int(bool(item.fill)))
            vals, kind = item.params, item.kind
            if kind == "rect":
                x, y, w, h = vals
                doc.rect(x, -y - h, w, h, **style)
            elif kind == "circle":
                x, y, r = vals
                doc.circle(x, -y, r, **style)
            elif kind == "path":
                path = doc.beginPath()
                path.moveTo(vals[0][0], -vals[0][1])
                for x, y in vals[1:]:
                    path.lineTo(x, -y)
                doc.drawPath(path, **style)
            elif kind == "image":
                x, y, w, h, data = vals
                doc.drawImage(ImageReader(io.BytesIO(data)), x, -y - h, w, h)
            elif kind == "text":
                x, y, txt, size, bold, align = vals
                doc.setFont(FONT[bold], size)
                {"start": doc.drawString, "middle": doc.drawCentredString,
                 "end": doc.drawRightString}[align](x, -y, txt)
            doc.restoreState()
        doc.showPage()

    def png(self, file, dpi, tags=None):
        ratio = dpi / 72
        size = (round(self.width * ratio), round(self.height * ratio))
        img = Image.new("RGB", size, "white") if tags is None else Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")
        for ox, oy, item in self.selected(tags):
            def at(x, y):
                return round((ox + x) * ratio), round((oy + y) * ratio)

            def shade(value):
                return (*color(value), round(item.alpha * 255)) if value else None

            fill, stroke = shade(item.fill), shade(item.stroke)
            width = max(1, round(item.width * ratio))
            vals, kind = item.params, item.kind
            if kind in ("rect", "image"):
                x, y, w, h = vals[:4]
                left, top = at(x, y)
                right, bottom = at(x + w, y + h)
                if right <= left or bottom <= top:
                    continue
                if kind == "rect":
                    draw.rectangle((left, top, right - 1, bottom - 1), fill=fill, outline=stroke, width=width)
                else:
                    pic = open_png(vals[4]).resize((right - left, bottom - top), Image.LANCZOS)
                    img.paste(pic, (left, top))
            elif kind == "circle":
                x, y, r = vals
                draw.ellipse((at(x - r, y - r), at(x + r, y + r)), fill=fill, outline=stroke, width=width)
            elif kind == "path":
                points = [at(x, y) for x, y in vals]
                if fill:
                    draw.polygon(points, fill)
                if stroke:
                    draw.line(points, stroke, width=width, joint="curve")
            elif kind == "text":
                x, y, txt, height, bold, align = vals
                font = _pil_font(FONT[bold], max(1, round(height * ratio)))
                draw.text(at(x, y), txt, font=font, fill=fill,
                          anchor={"start": "ls", "middle": "ms", "end": "rs"}[align])
        img.save(file, dpi=(dpi, dpi), compress_level=3)

    def export(self, stem, cfg, *, tags=None):
        stem.parent.mkdir(parents=True, exist_ok=True)
        formats = cfg["formats"]
        if "svg" in formats:
            self.svg(stem.with_suffix(".svg"), tags)
        if "pdf" in formats and tags is None:
            pdf(stem.with_suffix(".pdf"), [self], self.title)
        if "png" in formats:
            self.png(stem.with_suffix(".png"), cfg["dpi"], tags)


def pdf(path, pages, title):
    doc = canvas.Canvas(str(path), pagesize=(W, W), invariant=1, pageCompression=1,
                        pdfVersion=(1, 4), initialFontName=FONT[False])
    doc.setTitle(title)
    doc.setAuthor("CASR")
    doc.setCreator("CASR Fig. 6 CPU redraw")
    for page in pages:
        doc.bookmarkPage(page.name)
        doc.addOutlineEntry(page.title, page.name, level=0, closed=False)
        page.paint_pdf(doc)
    doc.save()
