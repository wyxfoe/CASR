"""Delivery checks work with small temporary fixtures outside the evidence tree."""
from __future__ import annotations

import csv
from pathlib import Path
import zipfile

import pytest

from scripts.fig6.verify import bundle
from scripts.fig6.verify.common import digest
from scripts.fig6.verify.preview import draw


@pytest.fixture()
def package(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    root = tmp_path / "CASR_Fig6_Source_test"
    (root / "00_index").mkdir(parents=True)
    (root / "00_index/index.html").write_text(
        '<a href="../README.md">Read</a> <a href="manifest.csv">Manifest</a>', encoding="utf-8")
    (root / "README.md").write_text("Private scratch data\n", encoding="utf-8")
    return root


def test_small_zip64_and_tamper(package, tmp_path):
    info = bundle.pack(package)
    archive = package.with_suffix(".zip")
    assert info["zip64"] and info["files"] == 5 and info["relative_html_links"] == 2
    assert info["archive_sha256"] == digest(archive)
    assert b"PK\x06\x06" in archive.read_bytes()[-98:]
    with zipfile.ZipFile(archive, "r") as zf:
        assert zf.testzip() is None
        assert all(m.extract_version >= 45 for m in zf.infolist())
    read = bundle.unpack(archive, tmp_path / "fresh")
    assert read != package and bundle.check_root(read)["manifest_sha256"] == info["manifest_sha256"]
    (read / "README.md").write_text("Changed\n")
    with pytest.raises(ValueError, match="damaged"):
        bundle.check_root(read)
    with pytest.raises(ValueError, match="replace"):
        bundle.pack(package)


def test_rejects_missing_file_and_remote_reference(package):
    page = package / "00_index/index.html"
    for url in ("../nonexistent.png", "https://example.invalid", "../../outside", "//external"):
        page.write_text(f'<img src="{url}">', encoding="utf-8")
        with pytest.raises(ValueError):
            bundle.hygiene(package)


def test_rejects_absolute_paths_and_unapproved_payloads(package):
    note = package / "note.txt"
    note.write_text(str(Path("/") / "home" / "test-account" / "data"))
    with pytest.raises(ValueError, match="host path"):
        bundle.hygiene(package)
    note.unlink()
    alias = package / "alias"
    alias.symlink_to("README.md")
    with pytest.raises(ValueError, match="symlink"):
        bundle.regular(package)
    alias.unlink()
    (package / "example.pt").touch()
    with pytest.raises(ValueError, match="non-portable"):
        bundle.regular(package)


def test_edit_cannot_ship_unaggregated_material(package):
    renamed = package.rename(package.with_name("CASR_Fig6_Edit_test"))
    (renamed / "03_attention").mkdir()
    (renamed / "03_attention/README.md").touch()
    with pytest.raises(ValueError, match="raw evidence"):
        bundle.hygiene(renamed)


def test_public_preview_matches_data(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    folder = Path(__file__).resolve().parents[3] / "docs/results/fig6_20261230_031417"
    dest = tmp_path / "preview.svg"
    draw(folder / "data", dest)
    assert digest(dest) == digest(folder / "source_only.svg")
    text = dest.read_text()
    assert all(item not in text.lower() for item in ("<image", "href=", "base64", "<script", "<foreignobject"))
    assert text.count('<g id="T_') == 13


def test_restart_counts_are_actual_ledger_rows():
    data = Path(__file__).resolve().parents[3] / "docs/results/fig6_20261230_031417/data"
    def read_csv(name):
        with (data / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    calls = read_csv("calls.csv")
    assert len(calls) == len({r["job_id"] for r in calls}) == 78
    assert {r["job_id"] for r in calls if r["status"] == "complete"} == {"T_285_t52_NF_s1", "T_353_t52_NF_s1"}
    assert [r for r in calls if r["status"] != "complete"] == read_csv("unresolved.csv")
    assert [r for r in calls if r["status"].startswith("awaiting_")] == read_csv("resume.csv")
    assert sum(r["prefix_preview_only"] == "True" for r in calls) == 24
    assert all(r["new_plan_calls"] == r["failed_plan_calls"] == r["retries"] == "0" for r in calls)
