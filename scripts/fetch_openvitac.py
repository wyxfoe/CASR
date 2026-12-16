"""Fetch the pinned GelSight simulation release by task, with file verification."""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import random
import threading
import time

import requests

REV = "bf745956dbbf249dc37cf422063d40e13fb57421"
REPO = "FVL-Lab/OpenViTac"
TASKS = ["pull_drawer", "hardness_classify", "weight_classify"]
STREAMS = ["head", "wrist", "tactile_left", "tactile_right"]
META = {"info.json", "episodes.jsonl", "dataset_metadata.json", "tasks.jsonl", "conversion_manifest.jsonl"}
THREAD = threading.local()


def client():
    if not hasattr(THREAD, "http"):
        THREAD.http = requests.Session()
    return THREAD.http


def request(url, check):
    for attempt in range(8):
        try:
            with client().get(url, timeout=(15, 90)) as r:
                r.raise_for_status()
                return check(r.content)
        except (requests.RequestException, ValueError) as exc:
            if attempt == 7:
                # Signed download links must not be written to the logs.
                raise RuntimeError(f"download failed for {url.split('/')[-1]} ({type(exc).__name__})") from None
            time.sleep(min(2 ** attempt, 45) + random.random())


def valid(blob, item):
    if len(blob) != item["size"]:
        return False
    if "lfs" in item:
        return hashlib.sha256(blob).hexdigest() == item["lfs"]["oid"]
    header = ("blob %d\0" % len(blob)).encode()
    return hashlib.sha1(header + blob).hexdigest() == item["oid"]


def fetch(item, root, site):
    target = root / item["path"]
    if target.is_file():
        if valid(target.read_bytes(), item):
            return
        raise FileExistsError(f"Checksum mismatch, keeping old file {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    def verify(blob):
        if not valid(blob, item):
            raise ValueError("bad checksum")
        return blob
    payload = request(f"{site}/datasets/{REPO}/resolve/{REV}/{item['path']}", verify)
    temp = target.with_suffix(target.suffix + ".part")
    temp.write_bytes(payload)
    temp.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--kind", choices=["state", "video", "all"], default="all")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--site", default="https://huggingface.co")
    args = p.parse_args()
    site = args.site.rstrip("/")
    for kind in (["state", "video"] if args.kind == "all" else [args.kind]):
        paths = (["meta", "data/chunk-000"] if kind == "state" else
                 [f"videos/chunk-000/observation.images.{stream}" for stream in STREAMS])
        groups = {}
        for task in args.tasks:
            groups[task] = []
            for sub in paths:
                prefix = f"Simulation/GelSight_mini/{task}/{sub}"
                url = f"{site}/api/datasets/{REPO}/tree/{REV}/{prefix}"
                items = request(url, json.loads)
                if sub == "meta":
                    items = [i for i in items if Path(i["path"]).name in META]
                    if not {"info.json", "episodes.jsonl", "dataset_metadata.json"} <= {
                            Path(i["path"]).name for i in items}:
                        raise ValueError(f"missing metadata in {prefix}")
                elif len(items) != 100:
                    raise ValueError(f"expected 100 entries in {prefix}, got {len(items)}")
                for item in items:
                    path = Path(item["path"])
                    if path.parent != Path(prefix) or item["type"] != "file":
                        raise ValueError("unexpected path")
                groups[task].extend(items)
        manifest = dict(repo=REPO, revision=REV, files=groups)
        args.root.mkdir(parents=True, exist_ok=True)
        name = f"{kind}_{'-'.join(args.tasks)}.json"
        (args.root / name).write_text(json.dumps(manifest, indent=2))
        jobs = [x for pair in zip(*groups.values(), strict=True) for x in pair]
        print(kind, len(jobs), "files", sum(i["size"] for i in jobs), "bytes", flush=True)
        failed = []
        with cf.ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(fetch, x, args.root, site): x["path"] for x in jobs}
            for count, future in enumerate(cf.as_completed(futures), 1):
                if future.exception():
                    failed.append(futures[future])
                    print(failed[-1], str(future.exception())[:120], flush=True)
                if count % 50 == 0 or count == len(jobs):
                    print(kind, count, "/", len(jobs), "failures", len(failed), flush=True)
        if failed:
            raise RuntimeError(f"{len(failed)} missing files, re-run to resume")


if __name__ == "__main__":
    main()
