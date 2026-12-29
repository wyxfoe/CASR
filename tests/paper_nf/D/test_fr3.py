"""Exercise the split gate, row alignment and editable output with synthetic pixels."""
import base64
from xml.etree import ElementTree

import numpy as np
import pytest
from PIL import Image

from adaptive_audit.core import sha
from paper_nf.D.common import write_csv
from paper_nf.D.figure import render
from paper_nf.D.fr3 import EP, STREAMS, cached_frames, extract, fr3, selected, validation_record

BOUNDS = [0, 1480, 2302, 2921, 3361]


def test_partition_and_half_open_ranges():
    split = fr3.partitions()
    index = dict(split=split, records={EP: dict(split="val", first_missing="ok")},
                 start_inclusive_stop_exclusive=True)
    assert validation_record(index)["split"] == "val"
    split["test"].append(EP)
    with pytest.raises(ValueError, match="validation"):
        validation_record(index)
    with pytest.raises(ValueError, match="incomplete"):
        selected(BOUNDS[:-1])
    with pytest.raises(ValueError, match="crosses"):
        selected([0, 1477, *BOUNDS[2:]])
    rows = selected(BOUNDS)
    assert len(rows) == 12
    assert all(r["start"] <= r["frame"] < r["stop"] for r in rows)


def test_stream_selected_rows(tmp_path):
    arr = np.arange(120, dtype=np.uint8).reshape(10, 2, 2, 3)
    path = tmp_path / "rows.npz"
    np.savez_compressed(path, cams=arr)
    frames = [1, 7, 9]
    result = list(cached_frames(path, "cams", frames, arr.shape))
    np.testing.assert_array_equal(result, arr[frames])
    with pytest.raises(ValueError, match="format"):
        list(cached_frames(path, "cams", frames, (2, 10, 2, 3)))


def test_same_row_all_streams_and_duplicate_pads():
    pa = pytest.importorskip("pyarrow")
    groups = [{"observation.images."+k: [{"bytes": f"{k}{i}".encode()} for i in indices]
               for k in STREAMS} for indices in ([0, 1], [1, 2])]

    class Source:
        num_row_groups = 2

        class metadata:
            @staticmethod
            def row_group(i):
                return pa.table(groups[i])

        def read_row_group(self, i, *, columns, use_threads):
            assert use_threads is False
            return pa.table(groups[i]).select(columns)

    data, repeats = extract(Source(), [1, 3])
    assert repeats == {"tactile_left": 1, "tactile_right": 1}
    assert all(data[3, k] == (k+"2").encode() for k in STREAMS)
    with pytest.raises(ValueError, match="repeated"):
        extract(Source(), [2])
    with pytest.raises(ValueError, match="incomplete"):
        extract(Source(), [4])


def test_svg_embeds_unmodified_jpegs_and_rejects_changed_files(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    (source / "images").mkdir(parents=True)
    target.mkdir()
    rows = selected(BOUNDS)
    media = []
    for i, r in enumerate(rows):
        r["source_elapsed_s"] = i
        for j, stream in enumerate(STREAMS):
            file = f"images/{EP}_{r['frame']:04d}_{stream}.jpg"
            size = (16, 12) if j < 2 else (8, 14)
            Image.new("RGB", size, (i*18, j*45, 64)).save(source / file)
            media.append(dict(episode=EP, frame=r["frame"], stream=stream,
                              file=file, sha256=sha(source / file)))
    write_csv(source / "fr3_keyframes.csv", rows)
    write_csv(source / "fr3_media.csv", media)
    render(source, target)
    svg = ElementTree.parse(target / "fr3_ep195.svg")
    assert len(svg.findall(".//{*}image")) == 48 and svg.findall(".//{*}text")
    for item in svg.findall(".//{*}image"):
        uri = item.get("{http://www.w3.org/1999/xlink}href")
        original = source / "images" / (item.get("id")+".jpg")
        assert base64.b64decode(uri.split(",")[1]) == original.read_bytes()
    assert (target / "fr3_ep195.pdf").read_bytes().startswith(b"%PDF-")
    with Image.open(target / "fr3_ep195.png") as png:
        png.verify()
    (source / media[0]["file"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        render(source, target)
