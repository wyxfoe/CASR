"""Finite CPU receipt collection. No signing, simulation, reissuing or policy calls."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

from adaptive_plan import read, sha, require
from recog07_freeze_rollout_io import publish
from scripts.casr_st.controller.issue import schedule, key
from scripts.casr_st.spec import PARENT


class Destination:
    def __init__(self, tag, name):
        self.shell = os.environ[tag+"_SHELL"]
        self.host, path = os.environ[tag+"_LOCATION"].split(":", 1)
        self.path = Path(path)
        require(self.path.name == name and self.path.is_absolute() and ".." not in self.path.parts
                and re.fullmatch(r"/[a-zA-Z0-9_/.-]+", path) and not self.host.startswith("-"),
                "unidentified private root")

    def command(self, cmd, *, attempt=False):
        return subprocess.run([*shlex.split(self.shell),self.host,"set -eu; umask 077; "+cmd],
                              timeout=480,check=not attempt).returncode

    def transfer(self, src, dest):
        subprocess.run(["rsync","-a","--partial","--partial-dir=.rsync-partial","--timeout=360",
                        "--bwlimit="+os.getenv("CASR_RATE","45000"),"-e",self.shell,
                        str(src), str(dest)],check=True)

    def fetch(self, rel, folder, directory=False):
        folder.parent.mkdir(exist_ok=True,parents=True)
        self.transfer(self.host+":"+str(self.path/rel)+("/" if directory else ""),folder)

    def backup(self, rel, local, digest):
        dest = self.path/rel
        self.command(f'mkdir -p {dest.parent}; test ! -L {dest}; '
                     f'if test -e {dest}; then echo "{digest}  {dest}" | sha256sum --quiet -c -; fi')
        self.transfer(local, self.host+":"+str(dest))
        self.command(f'echo "{digest}  {dest}"|sha256sum --quiet -c -')


def migrate(root, node, relative, record):
    """Only release redundant raw buffers after two verified copies of this exact run."""
    require(record["mirrors"] == 2 and record["members_verified"] and record["verified"],
            "storage not certified")
    base = root/relative
    receipt = read(base/"completed.json")
    require(sha(base/"completed.json")==record["receipt_sha256"]
            and receipt["run_id"]==root.name and receipt["archive_complete"], "not own evidence")
    files = {r:h for r,h in receipt["sha256"].items() if r.startswith("raw/")}
    require(set(files)=={"raw/"+k+".rgb" for k in ("agentview","wristview","gsmini_left","gsmini_right")},
            "raw manifest")
    for p,h in files.items():
        require(not (base/p).is_symlink() and (not (base/p).exists() or sha(base/p)==h), "scratch changed")
    if node is not None:
        directory = node.path/relative
        args = [f'test "$(realpath {directory})" = "{directory}"', f'cd {directory}',
                f'echo "{record["receipt_sha256"]}  completed.json" | sha256sum --quiet -c -',
                f'echo "{record["archive_sha256"]}  {node.path/record["archive"]}" | sha256sum --quiet -c -']
        for p,h in files.items():
            args.append(f'test ! -L {p}; if test -f {p}; then echo "{h}  {p}" | sha256sum --quiet -c -; fi')
        for p in files:
            args.append(f'if test -f {p}; then unlink {p}; fi')
        node.command(";".join(args))
    for p in files:
        (base/p).unlink(missing_ok=True)
    package = root/record["archive"]
    if package.exists():
        require(sha(package)==record["archive_sha256"], "local archive changed")
        package.unlink()


def collect(root, job, source, store, migrate_scratch=True, *, local_render=False):
    from scripts.casr_st.rollout.score import media,archive
    token = key(job["mode"],job["seed"],job["scene"])
    receipt_dir = root/"control"/"collected"
    receipt_dir.mkdir(exist_ok=True)
    mark = receipt_dir/(token+".json")
    relative=Path(job["out"]).relative_to(root)
    suffix=relative.relative_to("rollout")
    folder=root/relative
    target=root/"media"/suffix
    if mark.exists():
        old=read(mark)
        require(old["receipt_sha256"]==sha(folder/"completed.json") and old["movie_sha256"]==sha(target/"video.mp4")
                and old["score_sha256"]==sha(target/"score.json"),"changed local evidence")
        return
    require(shutil.disk_usage(root).free > 7<<30, "local storage reserve")
    terminal=Path("control/finals")/(token+".json")
    start=time.monotonic()
    while True:
        if local_render:
            code = int(not (root/terminal).is_file())
        else:
            code=source.command("test -s "+str(source.path/terminal),attempt=True)
        if not code:
            break
        require(code==1 and time.monotonic()-start<2100, "inspect publisher before continuing")
        time.sleep(6)
    if not local_render:
        source.fetch(terminal,root/terminal)
    final=read(root/terminal)
    expected = root if local_render else source.path
    require(final["job"]==dict(job,out=str(expected/relative)), "unexpected issue identity")
    if not local_render:
        source.fetch(relative, folder, True)
    require(sha(folder/"completed.json")==final["receipt"] and sha(folder/"results.json")==final["native"],
            "changed result")
    result=media(folder,target)
    ep=result["episode"]
    require(ep["success"]==final["success"] and ep["steps"]==final["steps"] and
            ep["checkpoint_sha256"]==job["checkpoint_sha256"] and
            ep["config_hash"]==job["config_hash"] and "correct_lift" in ep, "terminal or score drift")
    rel=Path("evidence")/suffix.with_suffix(".tar.zst")
    package=root/rel
    info=archive(folder,package)
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks=[pool.submit(node.backup,rel,package,info["sha256"]) for node in (source,store)]
        for result_future in checks:
            result_future.result()
    record=dict(key=token,mode=job["mode"],seed=job["seed"],scene=job["scene"],success=ep["success"],
                steps=ep["steps"],correct_lift=ep["correct_lift"],receipt_sha256=final["receipt"],
                score_sha256=sha(target/"score.json"),movie_sha256=sha(target/"video.mp4"),
                archive=str(rel),archive_sha256=info["sha256"],members_verified=info["members"],
                bytes=info["bytes"],verified=info["verified"],mirrors=2,frames=ep["steps"]+1)
    publish(mark,record)
    print("VERIFIED", token, ep["success"],ep["correct_lift"],ep["steps"],info["bytes"],flush=True)
    if migrate_scratch and job["order"] >= len(PARENT):
        migrate(root,None if local_render else source,relative,record)
        publish(receipt_dir/(token+".migrated.json"),dict(sha256=sha(mark),time=time.time()))


def main(root,registry,start,end,local_render=False):
    source = Destination("SECOND_STORE" if local_render else "RENDER",root.name)
    store = Destination("ARCHIVE",root.name)
    require(source.host!=store.host and root.resolve()==root, "need separate stores")
    f=(root/"control"/"collect.lock").open("a")
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=schedule(root,registry)
    require(0<=start<end<=len(jobs), "wrong range")
    for job in jobs[start:end]:
        collect(root,job,source,store,local_render=local_render)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("registry")
    parser.add_argument("start",type=int)
    parser.add_argument("end",type=int)
    parser.add_argument("--local-render", action="store_true",
                        help="Use local terminal files and send to two independent remote archives")
    main(**vars(parser.parse_args()))
