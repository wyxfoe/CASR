"""Portable graphics checks use only temporary geometry and isolated colour samples."""
from __future__ import annotations

import base64
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("reportlab", reason="The standalone redraw environment includes ReportLab")
from scripts.fig6.render import build, graphics as g, layers as l, plates, protocol as p, redraw

SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}"


@pytest.fixture
def cfg():
    return p.read(build.ROOT / "config.json")


@pytest.fixture
def fonts(tmp_path):
    if not shutil.which("fc-match") or not Path("/usr/share/doc/fonts-lato/copyright").exists():
        pytest.skip("Lato fonts are distributed in the private redraw bundle")
    build.install_fonts(tmp_path / "fonts")
    g.init_fonts(tmp_path / "fonts")


def test_alternate_settings_and_window_checks(cfg):
    tracks = [dict(archive_key="A", scene="1"), dict(archive_key="B", scene="2")]
    cfg.update(main_track="A", scenes=[2], early_reference=25, late_reference=45,
               crop_xyxy=[16, 32, 240, 256], font_scale=1.1, annotations=False,
               formats=["svg"], heat_opacity=.5, panel_order=["b", "c", "a"])
    assert redraw.selected(cfg, tracks) == tracks[1:]
    for invalid in (dict(early_reference=43), dict(late_reference=27), dict(crop_xyxy=[0, 1, 222, 144]),
                    dict(heat_opacity=1.01), dict(panel_order=["a", "b", "a"]), dict(formats=["jpg"])):
        with pytest.raises(ValueError):
            redraw.selected(dict(cfg, **invalid), tracks)


def test_early_late_and_current_are_separate(cfg):
    for t in p.TIMES:
        assert l.get_ref(cfg, t, "early") in p.history(t)[:8]
        assert l.get_ref(cfg, t, "late") in p.history(t)[8:]
        assert l.get_ref(cfg, t, "current") == t
    assert p.map_key("agent", "early") == ("hist", (0, 0))
    assert p.map_key("wrist", "late") == ("hist", (1, 1))
    assert p.map_key("wrist", "current") == ("cur", (1,))


def test_grid_orientation_crop_and_difference_palette(cfg, tmp_path):
    # A geometric test patch, never a stand-in for an actual observation.
    grid = np.zeros((4, 4), dtype="f8")
    grid[0, 3], grid[2, 1] = -.2, .2
    limits = {"weights": 50, "difference": 20}
    cells = list(l.tiles(None, grid, True, cfg, limits))
    assert len(cells) == 16
    assert cells[3] == (.75, 0, 1, .25, cfg["difference_palette"][0])
    assert cells[9] == (.25, .5, .5, .75, cfg["difference_palette"][-1])
    assert l.map_color(0, True, cfg, limits) == cfg["difference_palette"][3]
    assert l.map_color(.125, False, cfg, limits) == cfg["raw_palette"][4]
    raw = l.Photo(b"", "", "", (128, 128), (64, 64, 192, 192))
    assert raw.point([96, 160]) == (.25, .75)
    clipped = list(l.tiles(raw, grid, True, cfg, limits))
    assert len(clipped) == 4 and clipped[2] == (0, .5, .5, 1., cfg["difference_palette"][-1])
    l.layer_grid(tmp_path, "sample", None, grid, True, cfg, limits)
    with Image.open(tmp_path / "sample_heat.png") as img:
        assert img.mode == "RGBA"
        assert img.getpixel((192, 0)) == (*g.color(cfg["difference_palette"][0]), round(255 * .65))
        assert img.getpixel((65, 129))[:3] == g.color(cfg["difference_palette"][-1])
    assert not (tmp_path / "sample_overlay.png").exists()
    root = ET.parse(tmp_path / "sample_heat.svg")
    assert len(root.findall(".//" + SVG + "rect")) == 16
    assert root.find(".//" + SVG + "image") is None


def test_no_seams_or_overshoot_in_either_scale(cfg, fonts):
    for signed in (False, True):
        page = g.Page("bar", 120, 40)
        l.colorbar(page, signed, cfg, {"weights": 49.5, "difference": 20}, 5, 11, 100)
        spans = [it.params for _, _, it in page.items if it.tag == "colorbar"]
        assert len(spans) == 100 and spans[0][0] == 5
        assert all(x + w > spans[i + 1][0] for i, (x, _, w, _) in enumerate(spans[:-1]))
        assert max(x + w for x, _, w, _ in spans) == pytest.approx(105)


def test_editable_groups_self_contained_images_and_determinism(cfg, fonts, tmp_path):
    test_colors = g.as_png(Image.new("RGB", (8, 8), "teal"))
    fig = g.Page("proof", g.W, 70)
    with fig.group("b", "t048", "agent"):
        fig.image(test_colors, 0, 0, 8, 8)
        fig.rect(1, 1, 2, 2, "#00ff00", alpha=.65, tag="heat")
        fig.text(10, 20, "τ = 0 · 4 × 4 · ΔE − √", 9)
    assert redraw.compatible(fig) == 9
    for name in ("copy1", "copy2"):
        fig.export(tmp_path / name, cfg)
    for ext in ("svg", "pdf", "png"):
        assert p.sha(tmp_path / ("copy1." + ext)) == p.sha(tmp_path / ("copy2." + ext))
    root = ET.parse(tmp_path / "copy1.svg")
    assert root.getroot().attrib["width"] == "178mm"
    identifiers = [n.attrib["id"] for n in root.findall(".//" + SVG + "g")]
    assert len(set(identifiers)) == len(identifiers) == 3
    assert "t048--agent--heat" in identifiers[1]
    assert root.find(".//" + SVG + "text").text.startswith("τ")
    link = root.find(".//" + SVG + "image").attrib[XLINK + "href"]
    assert link.startswith("data:image/png;base64,") and base64.b64decode(link.split(",")[1]) == test_colors
    with Image.open(tmp_path / "copy1.png") as img:
        assert img.width == round(178 * 600 / 25.4)
        assert img.info["dpi"][0] == pytest.approx(600, abs=.01)


def test_no_unverified_or_missing_roi_markers():
    assert not l.annotations({}, "agent", 27)
    roi = dict(agent=dict(t027={"target": dict(visible=False, center_xy=[5, 5]),
                               "distractor": dict(visible=True, center_xy=[7, 7])}))
    assert list(l.annotations(roi, "agent", 27)) == ["distractor"]
    assert l.detail_crop({}) is None
    x, y, right, bottom = l.detail_crop(l.annotations(roi, "agent", 27))
    assert (x, y) == (0, 0) and (right, bottom) == (56, 56)


def test_title_distinguishes_source_only_points_from_matched_pairs(cfg, fonts):
    row = dict(archive_key="example", scene=123, train_seed=1, source_mode="NF", end_t=52,
               paired=0, source_E=.11, NF_minus_V_E=None)
    unpaired = plates.paired_changes([row], cfg)
    assert unpaired.title == "Source-policy changes across trajectories"
    labels = [item.params[2] for _, _, item in unpaired.items if item.kind == "text"]
    assert any("0/1 tracks" in label for label in labels)
    paired = plates.paired_changes([dict(row, paired=1, NF_minus_V_E=.02)], cfg)
    assert paired.title == "Paired changes across trajectories"
