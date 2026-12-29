"""Manifest, pack and independently round-trip the two private archives. No network access."""
from __future__ import annotations

import argparse
from collections import Counter
from html.parser import HTMLParser
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import subprocess
import sys
from urllib.parse import unquote, urlsplit
import zipfile

from .common import check, checksum_list, cpu_only, digest, load, output_csv, output_json, rows

MANIFEST = "00_index/manifest.csv"
SEAL = "00_index/READY"
SUMS = "00_index/SHA256SUMS"
RESERVED = {MANIFEST, SEAL, SUMS}
TEXT = {".md", ".json", ".jsonl", ".csv", ".tex", ".txt", ".py", ".html", ".svg", ".sh", ""}
DENY = {".pt", ".ckpt", ".safetensors", ".pem", ".key", ".pkl", ".pyd", ".pth", ".pyc", ".pfx"}
DRAWN = ("04_layers", "05_figures", "06_data/fig6")
SENSITIVE = re.compile(
    r"(?<![\w.])/(?:home|Users|root|mnt|tmp|var/tmp|workspace|opt|private/tmp)/|file:[/\\]{2}|"
    r"\b[A-Za-z]:\\(?:Users|Windows)\\|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|"
    r"\b(?:gh[pousr]_[A-Za-z0-9]{24,}|github_pat_\w{24,}|GPU-[\da-fA-F]{8}-[\da-fA-F]{4}-)|"
    r"(?<![\d.])(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.(?:\d{1,3}\.){1,2}\d{1,3}(?![\d.])"
)


class Links(HTMLParser):
    def __init__(self, root, page):
        super().__init__()
        self.root = root.resolve()
        self.page = page
        self.count = 0

    def handle_starttag(self, tag, attrs):
        check(tag not in ("script", "iframe", "object", "embed", "base"), "unexpected active content")
        for key, value in attrs:
            if key not in ("src", "href", "poster"):
                continue
            link = urlsplit(value)
            check(not link.scheme and not link.netloc and not link.path.startswith("/"), "nonlocal URI")
            target = (self.page.parent / unquote(link.path)).resolve() if link.path else self.page
            # At preflight the generated checksum catalog is the only forward reference.
            will_generate = not (self.root / SEAL).exists() and target in {self.root / r for r in RESERVED}
            check(target.is_relative_to(self.root) and (target.exists() or will_generate),
                  "unresolved local link " + value)
            self.count += 1


def regular(root):
    check(root.is_dir() and not root.is_symlink(), "not a regular directory")
    output, seen = {}, set()
    for p in sorted(root.rglob("*")):
        check(not p.is_symlink(), "symlink in package")
        if p.is_dir():
            continue
        rel = p.relative_to(root).as_posix()
        check(p.is_file() and not p.name.startswith(".") and p.suffix.lower() not in DENY
              and rel.casefold() not in seen and not any(c in rel for c in "\n\r\t\\:"),
              "non-portable file " + rel)
        seen.add(rel.casefold())
        output[rel] = p
    return output


def hygiene(root):
    assets = regular(root)
    counts = Counter()
    for rel, item in assets.items():
        ext = item.suffix.lower()
        if ext not in TEXT:
            continue
        value = item.read_text(encoding="utf-8-sig")
        if ext == ".svg":
            # Encoded, approved photograph bytes are inspected separately by artwork.svg.
            value = re.sub(r'data:image/png;base64,[A-Za-z0-9+/=]+', 'PNG', value)
            check(not re.search(r'(?:href="(?!PNG")|<script\b|<foreignObject\b)', value), "linked SVG " + rel)
        check(not SENSITIVE.search(value), "possible host path, local identifier or credential in " + rel)
        if ext == ".html":
            scan = Links(root, item)
            scan.feed(value)
            scan.close()
            counts["relative_html_links"] += scan.count
        counts["text_files"] += 1
    # Original tarballs retain their historical internal receipts, outside the redraw program.
    counts["sealed_native_archives"] = sum(name.endswith(".tar.zst") for name in assets)
    if root.name.startswith("CASR_Fig6_Edit_"):
        check(not any(p.startswith(("01_originals/", "02_inputs/", "03_attention/")) for p in assets),
              "raw evidence in edit kit")
    return dict(counts)


def finish(root):
    assets = regular(root)
    check(not RESERVED.intersection(assets), "manifest already present")
    data = [dict(path=rel, bytes=p.stat().st_size, sha256=digest(p)) for rel, p in assets.items()]
    output_csv(root / MANIFEST, data)
    data.append(dict(path=MANIFEST, sha256=digest(root / MANIFEST)))
    with (root / SUMS).open("x", encoding="utf-8") as stream:
        for d in data:
            stream.write(f"{d['sha256']}  {d['path']}\n")
    (root / SEAL).write_text(digest(root / SUMS) + "  " + SUMS + "\n", encoding="utf-8")


def check_root(root):
    listing = regular(root)
    signature = (root / SEAL).read_text(encoding="utf-8").split()
    check(len(signature) == 2 and signature[1] == SUMS, "wrong package seal")
    entries = checksum_list(root / SUMS, signature[0])
    check(set(entries) == listing.keys() - {SUMS, SEAL}, "unlisted, missing or extra file")
    check(entries[MANIFEST] == digest(root / MANIFEST), "manifest checksum")
    catalog = list(rows(root / MANIFEST))
    check(len(catalog) + 1 == len(entries) and {row["path"] for row in catalog} == set(entries) - {MANIFEST},
          "bad manifest paths")
    for row in catalog:
        rel = row["path"]
        p = listing[rel]
        check(p.stat().st_size == int(row["bytes"]) and digest(p) == row["sha256"] == entries[rel],
              "damaged package file " + rel)
    return dict(files=len(listing), bytes=sum(p.stat().st_size for p in listing.values()),
                manifest_sha256=entries[MANIFEST], **hygiene(root))


def end64(path):
    """Also write a ZIP64 central directory terminator for small unspanned archives.

    The standard library emits ZIP64 local headers on request. For small archives
    it otherwise emits only the classic terminator. The extra two records retain
    the same counts and offsets and do not change any member.
    """
    with path.open("r+b") as f:
        f.seek(-42, os.SEEK_END)
        if f.read(4) == b"PK\x06\x07":
            return
        f.seek(-22, os.SEEK_END)
        pointer = f.tell()
        sig, d, start, n, count, size, offset, comment = struct.unpack("<4s4H2IH", f.read(22))
        check(sig == b"PK\x05\x06" and not (d or start or comment) and n == count
              and pointer == offset + size, "unexpected end of archive")
        f.seek(pointer)
        f.write(struct.pack("<4sQ2H2I4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, n, count, size, offset))
        f.write(struct.pack("<4sIQI", b"PK\x06\x07", 0, pointer, 1))
        f.write(struct.pack("<4s4H2IH", sig, 0, 0, 65535, 65535, 0xffffffff, 0xffffffff, 0))


def pack(root):
    cpu_only()
    archive = root.with_suffix(".zip")
    partial = archive.with_suffix(".zip.part")
    check(not archive.exists() and not partial.exists(), "refuse to replace a delivery archive")
    source = root.name.startswith("CASR_Fig6_Source_")
    check(source or root.name.startswith("CASR_Fig6_Edit_"), "archive root")
    if not (root / SEAL).exists():
        hygiene(root)
        finish(root)
    report = check_root(root)
    check(shutil.disk_usage(root.parent).free > report["bytes"] + (1 << 30), "insufficient space for archive")
    with zipfile.ZipFile(partial, mode="x", allowZip64=True) as zf:
        for rel, item in regular(root).items():
            member = zipfile.ZipInfo(root.name + "/" + rel, (2000, 1, 1, 0, 0, 0))
            member.create_system = 3
            if source:
                member.create_version = member.extract_version = 45
            member.external_attr = (stat.S_IFREG | 0o600) << 16
            member.compress_type = zipfile.ZIP_STORED if item.suffix in (".zst", ".gz") else zipfile.ZIP_DEFLATED
            member.file_size = item.stat().st_size
            with item.open("rb") as f, zf.open(member, "w", force_zip64=source) as g:
                shutil.copyfileobj(f, g, length=1024 * 1024)
    if source:
        end64(partial)
    with zipfile.ZipFile(partial) as trial:
        check(len(trial.infolist()) == report["files"] and
              all(i.extract_version >= 45 or not source for i in trial.infolist()), "bad ZIP directory")
    report.update(archive=archive.name, zip64=source, archive_bytes=partial.stat().st_size,
                  archive_sha256=digest(partial))
    partial.rename(archive)
    with archive.with_suffix(".zip.sha256").open("x", encoding="utf-8") as f:
        f.write(report["archive_sha256"] + "  " + archive.name + "\n")
    output_json(archive.with_suffix(".zip.json"), report)
    return report


def unpack(archive, fresh):
    proof = load(archive.with_suffix(".zip.json"))
    check(proof["archive_bytes"] == archive.stat().st_size and proof["archive_sha256"] == digest(archive),
          "wrong archive on disk")
    fresh.mkdir(parents=True, exist_ok=False)
    check(shutil.disk_usage(fresh).free > proof["bytes"] + (1 << 30), "insufficient temporary space")
    with zipfile.ZipFile(archive) as zf:
        files = zf.infolist()
        check(len(files) == proof["files"] and sum(i.file_size for i in files) == proof["bytes"],
              "incorrect ZIP member count or size")
        for i in files:
            parts = PurePosixPath(i.filename).parts
            check(len(parts) > 1 and parts[0] == archive.stem and ".." not in parts and
                  "\\" not in i.filename and stat.S_ISREG(i.external_attr >> 16), "unsafe ZIP member")
            dest = fresh.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(i) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
    root = fresh / archive.stem
    check(all(proof[k] == v for k, v in check_root(root).items()), "unpacked consistency")
    return root


def compare(expected, actual):
    from PIL import Image, ImageChops
    records = regular(actual)
    files = {}
    for name in DRAWN:
        files.update({name + "/" + rel: p for rel, p in regular(expected / name).items()})
    check(files.keys() == records.keys(), "rebuild set differs")
    counts = Counter()
    for key, original in files.items():
        new = records[key]
        check(digest(original) == digest(new), "round-trip output differs " + key)
        if original.suffix == ".png":
            with Image.open(original) as a, Image.open(new) as b:
                check(a.mode == b.mode and a.size == b.size and
                      all(channel.getbbox() is None for channel in ImageChops.difference(a, b).split()),
                      "non-identical PNG channel " + key)
                counts["pixels"] += a.width * a.height
        counts[original.suffix[1:] or "marker"] += 1
    return dict(identical_files=len(files), by_type_and_pixels=dict(counts))


def roundtrip(archive, fresh, reference):
    cpu_only()
    root = unpack(archive.resolve(), fresh)
    profile = fresh / "profile"
    profile.mkdir()
    env = {"PATH": os.defpath, "HOME": str(profile), "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with (fresh / "redraw.log").open("xb") as output:
        subprocess.run([sys.executable, "-B", "07_rebuild/redraw.py"], cwd=root, env=env,
                       check=True, stdout=output, stderr=subprocess.STDOUT)
    report = dict(archive=archive.name, sha256=digest(archive), execution="CPU",
                  clean_environment=True, **compare(reference, root / "redrawn"))
    output_json(fresh / "proof.json", report)
    return report


def main():
    cpu_only()
    os.umask(0o077)
    cmd = argparse.ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="op", required=True)
    for name in ("scan", "check", "pack"):
        sub.add_parser(name).add_argument("root", type=Path)
    rt = sub.add_parser("roundtrip")
    for name in ("archive", "fresh", "reference"):
        rt.add_argument(name, type=Path)
    args = cmd.parse_args()
    if args.op == "roundtrip":
        report = roundtrip(args.archive, args.fresh.resolve(), args.reference)
    else:
        report = {"scan": hygiene, "check": check_root, "pack": pack}[args.op](args.root)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
