"""Fetch and verify only the selected UniVTAC 5.1 train/val artifacts, with resumable transfers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

REV = "e1aee7b0c95543b535e0146b2de3ee1bc6ddaabd"
DATA = "https://huggingface.co/datasets/byml/UniVTAC/resolve/" + REV
API = "https://huggingface.co/api/datasets/byml/UniVTAC/tree/" + REV
SPLIT = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tacloop/splits.py"))["split_names"]


def get(url, dest, expected=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    def ok(path):
        if not path.is_file():
            return False
        if not expected:
            return bool(json.loads(path.read_bytes()))
        if path.stat().st_size != expected["size"]:
            return False
        h = hashlib.sha256()
        with path.open("rb") as f:
            for buf in iter(lambda: f.read(2**20), b""):
                h.update(buf)
        return h.hexdigest() == expected["oid"]
    if ok(dest):
        return
    if dest.exists():
        raise ValueError(f"unverified existing file {dest}")
    path = dest.with_suffix(dest.suffix+".part")
    if not ok(path):
        cmd = ["curl", "-fLsS", "--http1.1", "--connect-timeout", "12", "--max-time", "600", "--retry", "4",
               "--retry-delay", "5", "--create-dirs", "--output", str(path)]
        if expected and path.is_file() and path.stat().st_size:
            cmd += ["--continue-at", "-"]
        subprocess.run(cmd+[url], check=True)
    if not ok(path):
        raise ValueError(f"mismatch in {path}")
    path.rename(dest)


def fetch(base, task, count, workers):
    prefix = "isaac51/"+task
    index = base/(task+"_index.json")
    get(f"{API}/{prefix}/hdf5", index)
    items = {int(Path(r["path"]).stem):r for r in json.loads(index.read_text())}
    if set(items) != set(range(100)):
        raise ValueError("unexpected episode IDs")
    dest = base/"data"/prefix
    get(f"{DATA}/{prefix}/metadata.json", dest/"metadata.json")
    meta = json.loads((dest/"metadata.json").read_text())
    names = [f"episode_{i:03d}" for i in range(100)]
    tr,va,te = SPLIT(names, seed=0)
    selected = tr[:count]+va[:min(len(va), max(2, count//8))]
    if len(set(selected) & set(te)) or len(tr) != 80:
        raise ValueError("invalid split")
    def transfer(key):
        i = int(key[-3:])
        entry = items[i]
        path = f"{prefix}/hdf5/{i}.hdf5"
        if entry["path"] != path or meta[str(i)]["result"] != "success":
            raise ValueError("missing nominal demonstration")
        get(f"{DATA}/{path}",base/"data"/path,entry["lfs"])
        print(task, i, entry["size"], "verified", flush=True)
        return dict(file=path,seed=meta[str(i)]["seed"],sha256=entry["lfs"]["oid"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        reports = dict(zip(selected,pool.map(transfer,selected)))
    result = dict(version=REV,task=task,train=selected[:count],val=selected[count:],excluded_test=len(te),
                  metadata=hashlib.sha256((dest/"metadata.json").read_bytes()).hexdigest(), files=reports)
    out = dest/f"verified_{count}.json"
    if out.exists():
        if json.loads(out.read_text()) != result:
            raise ValueError("archive changed")
    else:
        with out.open("x") as fp:
            json.dump(result, fp, indent=2)
    print("COMPLETE",task,len(reports),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/univtac_20261223"))
    p.add_argument("--task",choices=["grasp_classify","lift_can","lift_bottle","insert_hole","insert_tube",
                                     "insert_HDMI","pull_out_key","put_bottle_in_shelf"],required=True)
    p.add_argument("--train",choices=[1,16,80],type=int,default=16)
    p.add_argument("--workers",type=int,choices=range(1,5),default=3)
    a = p.parse_args()
    fetch(a.root,a.task,a.train,a.workers)
