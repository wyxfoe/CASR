"""Independent, predeclared *development* geometries. The original split stays sealed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from collect_casr_crossed import (HISTORY, PREFIX, ROOT, TRANSFER, VIDEO_TICKS, collect,
                                  design, geometry, paired_task, save_json, sha, validate_pair)


GROUPS = tuple(f'g{i}' for i in range(100,112))


def protocol():
    original = {g for subset in design().values() for g in subset}
    if original.intersection(GROUPS) or len(set(GROUPS)) != len(GROUPS):
        raise ValueError("reused geometry")
    return dict(groups=list(GROUPS), geometry={k:geometry(k) for k in GROUPS},
                role="additional development only; no refitting", seeds=["heavy","light"],
                fps=60, history=HISTORY, prefix=PREFIX, video_ticks=list(VIDEO_TICKS), transfer=TRANSFER,
                source={k:sha(ROOT/"scripts"/k) for k in
                        ("collect_casr_crossed.py","openvitac_transfer.py","collect_casr_challenge.py")})


def record(out):
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    out.mkdir(exist_ok=True,parents=True)
    plan = protocol()
    plan["openvitac"] = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    manifest = out/"manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("changed challenge")
    else:
        save_json(manifest,plan)
    base = resolve_task("weight_classification",sensor="gsmini")
    sim.require_tactile_worker(base.actors,tactile_worker=True)
    records = {}
    with sim.launch(dt=1/120) as cfg:
        for group in GROUPS:
            directory = out/group
            directory.mkdir(exist_ok=True)
            for layout in (0,1):
                task = paired_task(base,group,layout)
                with sim.Env(task,cfg,evaluate_success=False) as env:
                    for mass in (0,1):
                        f = directory/f"l{layout}_m{mass}.npz"
                        meta = f.with_suffix(".json")
                        if meta.exists():
                            rec = json.loads(meta.read_text())
                        else:
                            print("START",group,layout,mass,flush=True)
                            data,rec = collect(env,task,mass,layout)
                            with f.open("xb") as stream:
                                np.savez_compressed(stream,**data)
                            rec.update(sha256=sha(f))
                            save_json(meta,rec)
                        if sha(f)!=rec["sha256"]:
                            raise ValueError(f"changed file {f}")
                        records[str(f.relative_to(out))] = rec
                        print("DONE",group,layout,mass,rec,flush=True)
            validate_pair(directory)
        save_json(out/"complete.json",records)
        print("FINISHED",len(records),"independent development traces",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    record(p.parse_args().out.resolve())
