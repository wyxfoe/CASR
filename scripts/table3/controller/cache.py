"""Second CPU readback of only the declared Recog 07 train/validation cache."""
import os
from pathlib import Path

from adaptive_plan import read, sha, require, emit, encoded
from scripts.table3.protocol import CACHE, CACHE_PLAN


def attest(folder, out):
    require(sha(folder/"complete.json") == CACHE and sha(folder/"plan.json") == CACHE_PLAN, "unbound files")
    data = read(folder/"complete.json")
    require(len(data["shards"]) == 90, "not the native development cache")
    shards = []
    totals = {"train": 0, "val": 0}
    for i, part in enumerate(data["shards"]):
        name = part["file"]
        require(Path(name).name == name and part["split"] == ("train" if i < 80 else "val"),
                "unknown shard or split")
        require(sha(folder/name) == part["sha256"], "changed shard "+name)
        shards.append(part)
        totals[part["split"]] += part["n"]
        print("SHARD", i, name, part["n"], flush=True)
    require(totals == dict(train=20933,val=2318), "wrong window counts")
    for name in ("sensor.pt", "replay.npz"):
        require(sha(folder/name) == data[name.split('.')[0]+"_sha256"], "cache companion "+name)
    emit(out, encoded(dict(shards=shards, windows=totals, cache=CACHE, plan=CACHE_PLAN)))
    print("CACHE_VERIFIED", len(shards), totals)


if __name__ == "__main__":
    run = Path(os.environ["CASR_RUN"])
    attest(run/"cache/recog07", Path(os.environ["CASR_LEASE"])/"shards.json")
