"""Layout-only unit fixtures. Production figures exclusively consume sealed result tables."""
import xml.etree.ElementTree as ET

from PIL import Image

from scripts.casr_st.analysis import figures as fig


def assert_onsheet(figure):
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    bounds = figure.bbox
    # Matplotlib creates extra tick objects beyond the limits. The tight box
    # includes labels actually painted by each axis, including its legend.
    extent = figure.get_tightbbox(renderer).transformed(figure.dpi_scale_trans)
    assert bounds.contains(*extent.p0) and bounds.contains(*extent.p1)


def test_spatial_grid_is_editable_and_vector(tmp_path):
    with fig.mpl.rc_context(fig.STYLE):
        doc, (a, b, c, d) = fig.canvas(["Events", "Anonymous grid", "Actions", "Effect"])
        grids = [dict(scene=i, agentview_s0=.5, **{f"agentview_s0_{j}": 1/16 for j in range(16)})
                 for i in fig.CASES]
        actions = [dict(scene=i, index=j, agentview_s0=.6) for i in fig.CASES for j in range(4)]
        contrasts = [dict(contrast="S_"+arm, metric=metric, ci95_low_pp=-10, ci95_high_pp=15, delta_pp=2)
                     for arm in fig.OLD for metric in ("success", "correct_lift")]
        fig.grids(doc, b, grids)
        fig.actions(c, actions)
        fig.forest(d, contrasts, spatial=True)
        assert_onsheet(doc)
        fig.save(doc, tmp_path, "test", "test")
    svg_bytes = (tmp_path / "test.svg").read_bytes()
    assert b" \n" not in svg_bytes and b"\t\n" not in svg_bytes
    svg = ET.parse(tmp_path / "test.svg").getroot()
    assert not svg.findall(".//{*}image")
    assert svg.findall(".//{*}text")
    body = (tmp_path / "test.pdf").read_bytes()
    assert b"/Subtype /Image" not in body and b"/Subtype /Type3" not in body
    with Image.open(tmp_path / "test.png") as picture:
        assert picture.size == (2148, 1332) and round(picture.info["dpi"][0]) == 300


def test_full_temporal_layout_with_current():
    with fig.mpl.rc_context(fig.STYLE):
        doc, (a, b, c, d) = fig.canvas(["Timing", "Visibility", "Outcomes", "Latency"])
        outcomes = [dict(parent_mode=m, visual_sampling=w, success_pct=100, correct_lift_pct=100)
                    for m in ("V", "NF") for w in ("current", "short", "long")]
        clocks = [dict(mode=m, p50_ms=105, p95_ms=106, deadline_ms=200)
                  for m in ("V", "D", "NF_CUR", "V_SHORT", "NF_SHORT", "NF")]
        fig.outcome_bars(c, outcomes)
        fig.latency(d, clocks)
        assert len(c.patches) == 12
        assert_onsheet(doc)
        fig.plt.close(doc)
