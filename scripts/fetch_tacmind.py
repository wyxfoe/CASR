"""Pin, resume and verify GSmini shards and simulator assets for the CASR pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import requests

DATA_REV = "2178cf87f8992b7b659631078dbc22e6c4b95e54"
ASSET_REV = "ff6a6b86c35d3bbd86587d6772793c56ab2bbfab"
ASSET_MS = "de16a069826c9087682d8b00f8c00db366819e67"
ASSET = "tacmind-assets-2026-11-27.tar.gz"
ASSET_SHA = "01ac657bfdb151ad51657a686ecc21466495cad4585202467e5c102954e652c3"
HF = "https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/resolve"
MS = "https://modelscope.cn/datasets/shijiaxin/TacMind-Bench/resolve"
TASKS = ("precision/04", "dynamic/00", "recog/03", "recog/07", "dynamic/03")


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checksums(path):
    result = {}
    for row in path.read_text().splitlines():
        value, name = row.split()
        if not re.fullmatch("[a-f0-9]{64}", value) or not re.fullmatch(
                r"(collection\.json|README\.md|episodes-[0-9]{3}-[0-9]{3}\.tar)", name) or name in result:
            raise ValueError(f"invalid name or hash in {path}")
        result[name] = value
    expected = {"collection.json", "README.md", *(f"episodes-{i:03d}-{i+9:03d}.tar" for i in range(0, 100, 10))}
    if result.keys() != expected:
        raise ValueError(f"unexpected set of shards in {path}")
    return result


def fetch(urls, dest, expected, attempts=10):
    """Resume only a correctly ranged response. Never replace a completed file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected and digest(dest) != expected:
            raise ValueError(f"local checksum mismatch {dest}")
        return
    partial = dest.with_name(dest.name + ".part")
    for i in range(attempts):
        if expected and partial.exists() and digest(partial) == expected:
            partial.rename(dest)
            return
        offset = partial.stat().st_size if expected and partial.exists() else 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        delay = min(60, 2 ** i)
        try:
            with requests.get(urls[i % len(urls)], headers=headers, stream=True, timeout=(18, 100)) as r:
                if r.status_code == 429:
                    after = r.headers.get("Retry-After", "")
                    delay = max(delay, int(after) if after.isdigit() else 60)
                if r.status_code == 416 and offset:
                    partial.rename(partial.with_suffix(f".stale-{time.time_ns()}"))
                r.raise_for_status()
                if r.status_code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset:
                        raise ValueError("wrong range")
                    total = int(match[3])
                elif r.status_code == 200:
                    offset = 0
                    total = int(r.headers.get("Content-Length", 0))
                else:
                    raise ValueError("unexpected status")
                with partial.open("ab" if offset else "wb") as out:
                    for chunk in r.iter_content(1 << 20):
                        out.write(chunk)
                if total and partial.stat().st_size != total:
                    raise ValueError("incomplete response")
                if expected and digest(partial) != expected:
                    partial.rename(partial.with_suffix(f".bad-{time.time_ns()}"))
                    raise ValueError("checksum mismatch")
                if not expected:
                    checksums(partial)
                partial.rename(dest)
                print("verified", dest, dest.stat().st_size, flush=True)
                return
        except (requests.RequestException, ValueError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", "")
            print("retry", dest, type(exc).__name__, status, i+1, flush=True)
            if i + 1 < attempts:
                time.sleep(delay)
    raise RuntimeError(f"could not verify {dest}")


def download(root, job):
    if job == "assets":
        fetch([f"{HF}/{ASSET_REV}/assets/{ASSET}", f"{MS}/{ASSET_MS}/assets/{ASSET}"],
              root / "downloads" / ASSET, ASSET_SHA)
        return
    path = root / "hdf5" / job
    folder = f"releases/gsmini/hdf5/{job}"
    url = f"{HF}/{DATA_REV}/{folder}"
    checksum_file = path / "SHA256SUMS"
    fetch([url + "/SHA256SUMS"], checksum_file, None)
    sums = checksums(checksum_file)
    for name, expected in sums.items():
        fetch([f"{url}/{name}", f"{MS}/master/{folder}/{name}"], path / name, expected)
    episodes = json.loads((path / "collection.json").read_bytes())["episodes"]
    if len(set(e["seed"] for e in episodes)) != 100 or len(episodes) != 100:
        raise ValueError(f"invalid catalog {job}")
    print("complete", job, len(episodes), "episodes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("jobs", choices=(*TASKS, "assets"), nargs="+")
    args = p.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for job in as_completed([pool.submit(download, args.root, name) for name in dict.fromkeys(args.jobs)]):
            job.result()
