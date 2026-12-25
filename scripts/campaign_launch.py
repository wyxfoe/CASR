"""Stage one clean revision, run a single approved entry, or fetch its sealed receipts.

Use init once, then stage, start and fetch per configuration. The ledger is append-only.
Credentials come from the caller's existing SSH masters. No automatic retries.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import tarfile
import tempfile

from campaign_shared import JOBS
from campaign_shared_plan import jobs, read, sha, spec_for, validate_plan, write
from casr_stdio import joined

TOP = Path(__file__).resolve().parents[1]
BASES = {"model": "/data/wyx/casr_20261221", "train": "/data/wyx/casr_20261221",
         "sim": "/home/ubuntu/casr_20261222"}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def git(*argv):
    return sp.check_output(["git", *argv], cwd=TOP).decode().strip()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def freeze(root):
    """All members come from git objects at HEAD. Never package the working directory."""
    check(not git("status", "--porcelain"), "commit changes before staging")
    rev = git("rev-parse", "HEAD")
    folder = root/"orchestrator"/"archives"/rev
    folder.mkdir(exist_ok=True, parents=True)
    blob = folder/"source.tar"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        f = Path(tmp)/"source.tar"
        sp.run(["git", "archive", "--format=tar", "-o", str(f), rev, "scripts", "tacloop"],
               check=True, cwd=TOP)
        with tarfile.open(f) as bundle:
            names = [m.name for m in bundle if not m.isdir()]
            check(all(bundle.getmember(n).isfile() and n.startswith(("scripts/", "tacloop/"))
                      for n in names), "non-code archive entry")
            check(set(names) == set(git("ls-files","scripts","tacloop").splitlines()), "missing source")
        check(all((TOP/n).is_file() for n in names), "missing checkout file")
        sums = "".join(f"{sha(TOP/n)}  {n}\n" for n in names)
        check(git("rev-parse", "HEAD") == rev and not git("status","--porcelain"), "concurrent edit")
        archive_sha = sha(f)
        if not blob.exists():
            (folder/"files.sha256").write_text(sums)
            f.rename(blob)
        check(sha(blob) == archive_sha
              and (folder/"files.sha256").read_text() == sums, "changed package")
    return rev, sha(blob), folder


def connect(side):
    who = "L20" if side == "sim" else "H200"
    host, sock = (os.environ[f"CASR_{who}_{k}"] for k in ("HOST","SOCKET"))
    check(re.fullmatch(r"[a-zA-Z0-9][@a-zA-Z0-9._-]+", host) and
          re.fullmatch(r"/[a-zA-Z0-9/_.-]+", sock), "invalid SSH endpoint")
    return ["ssh","-T","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15",
            "-o","ServerAliveInterval=30","-S",sock,host]


def remote(side, script):
    return sp.check_output(connect(side)+["bash -seu"], input=("umask 077\n"+script+"\n").encode()).decode()


def transfer(side, local, remote_path, *, fetch=False, listing=None):
    conn = connect(side)
    pair = [str(local), f"{conn[-1]}:{remote_path}"]
    args = ["rsync","-rt","--checksum","--mkpath","--partial-dir=.rsync-partial","--timeout=600",
            "-e",shlex.join(conn[:-1])]
    if listing is not None:
        args.extend(["--files-from="+str(listing)])
    sp.run(args+(pair[::-1] if fetch else pair), check=True)


def deploy(side, run, folder, rev, blob):
    base = BASES[side]
    sources = f"{base}/{run}/sources"
    dest = sources+"/"+blob
    cached = remote(side, f"""
if test -d {dest}; then
    cd {dest}
    echo '{blob}  source.tar' | sha256sum --quiet -c -
    echo '{sha(folder/"files.sha256")}  files.sha256' | sha256sum --quiet -c -
    sha256sum --quiet -c files.sha256
    cat ready
fi""").strip()
    if cached:
        check(cached == rev, "unexpected published revision")
        return
    tmp = remote(side, f"mkdir -p {sources}; mktemp -d {sources}/stage.XXXXXXXX").strip()
    check(re.fullmatch(re.escape(sources) + r"/stage\.[A-Za-z0-9]+", tmp), "bad temp path")
    transfer(side, folder/"source.tar", tmp+"/source.tar")
    transfer(side, folder/"files.sha256", tmp+"/files.sha256")
    extra = "" if side == "sim" else f"""
ln -s {base}/extras/roboverse_learn roboverse_learn
ln -s {base}/extras/runs runs
test -s runs/tactile_ae_v3.pt
test -d roboverse_learn/il
"""
    remote(side, f"""
cd {tmp}
echo '{blob}  source.tar' | sha256sum --quiet -c -
echo '{sha(folder/"files.sha256")}  files.sha256' | sha256sum --quiet -c -
tar -xf source.tar
sha256sum --quiet -c files.sha256
{extra}
echo {rev} >ready
chmod -R a-w scripts tacloop
chmod a-w ready files.sha256 source.tar
cd {sources}
exec 8>.publish.lock
flock 8
if test -d {dest}; then
    cmp {dest}/files.sha256 {tmp}/files.sha256
    cmp {dest}/ready {tmp}/ready
    cmp {dest}/source.tar {tmp}/source.tar
    (cd {dest} && sha256sum --quiet -c files.sha256)
else
    mv -T {tmp} {dest}
fi""")


def check_device(side, uuid):
    check(re.fullmatch("GPU-[a-f0-9-]{36}", uuid), "physical GPU UUID required")
    data = remote(side, f"""nvidia-smi -i {uuid} --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi -i {uuid} --query-compute-apps=pid --format=csv,noheader""").strip().splitlines()
    check(len(data) == 1, f"busy {side}: {data}")
    device, name, used, util = [x.strip() for x in data[0].split(",")]
    check(device == uuid and ("L20" if side=="sim" else "H200") in name and int(used)<1024
          and int(util)<10, f"wrong device or occupied {data}")
    return data[0]


def identity(a):
    return ("train_" if a.train else "") + a.job


def attempt_dir(a):
    return a.root/"orchestrator"/"jobs"/identity(a)/a.attempt


def stage(a):
    rev, blob, snapshot = freeze(a.root)
    spec = spec_for(a.root, a.job, "train" if a.train else "evaluate", rev)
    slot = attempt_dir(a)
    slot.mkdir(parents=True, exist_ok=False)
    write(slot/"job.json", spec)
    endpoints = {"train":a.hgpu} if a.train else {"model":a.hgpu,"sim":a.lgpu}
    work = dict(job=identity(a), run=a.root.name, attempt=a.attempt, stage=now(), revision=rev,
                archive=blob, spec_sha256=sha(slot/"job.json"), candidate=a.candidate, sides=endpoints)
    for side, uuid in endpoints.items():
        check_device(side, uuid)
        deploy(side, a.root.name, snapshot, rev, blob)
        dest = job_remote(side, work)
        remote(side, f"mkdir -p {dest.rsplit('/',1)[0]}; mkdir {dest}")
        transfer(side, slot/"job.json", dest+"/job.json")
        remote(side, f"echo '{work['spec_sha256']}  {dest}/job.json' | sha256sum --quiet -c -")
    write(slot/"deployment.json",work)
    print("STAGED",identity(a),rev,blob)


def job_remote(side, work):
    return f"{BASES[side]}/{work['run']}/jobs/{work['job']}/{work['attempt']}"


def launch(a, slot, work):
    check(a.train or a.accept_nvidia_eula, "missing simulation process license flag")
    check(not (slot/"started.json").exists(), "already attempted, inspect receipts first")
    spec = read(slot/"job.json")
    check(spec == spec_for(a.root, a.job, "train" if a.train else "evaluate", work["revision"]),
          "job no longer matches fixed configuration")
    commands, devices = {}, {}
    expected = {"train"} if a.train else {"model", "sim"}
    check(set(work["sides"]) == expected and re.fullmatch("[0-9a-f]{64}", work["archive"]),
          "invalid endpoints or source")
    for side, uuid in work["sides"].items():
        devices[side] = check_device(side, uuid)
        path = f"{work['run']}/sources/{work['archive']}/scripts/campaign_launch_peer.sh"
        argv = ["bash",path,side,work["run"],a.job,a.attempt,work["revision"],work["archive"],
                uuid,work["spec_sha256"],work["candidate"]]
        if side == "sim":
            argv.append("--accept-nvidia-eula")
        fds = "" if a.train else "exec 3<&0 4>&1 1>&2; "
        commands[side] = connect(side)+[f"{fds}cd {BASES[side]} && exec "+shlex.join(argv)]
    write(slot/"started.json",dict(start=now(), pid=os.getpid(), devices=devices,
                                   commands={s:cmd[-1] for s,cmd in commands.items()}))
    ok = False
    try:
        if a.train:
            sp.run(commands["train"],check=True)
        else:
            joined(commands["model"],commands["sim"])
        ok = True
    finally:
        write(slot/"returned.json",dict(end=now(),ok=ok))
    print("RETURNED",identity(a),ok)


def receive(slot, side, work):
    """Require exit receipt first. Fetch even failed runs, only promote verified successes."""
    remote_dir = job_remote(side, work)
    listing = remote(side, f"""cd {remote_dir}
test -s meta/exit_code
set -o pipefail
find . -path ./tmp -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum""")
    files = {}
    for line in listing.splitlines():
        h, p = line.split("  ./",1)
        check(re.fullmatch("[a-f0-9]{64}",h) and not p.startswith("/") and ".." not in Path(p).parts
              and p not in files, "unsafe transfer list")
        files[p] = h
    check(files.get("job.json")==work["spec_sha256"] and "meta/exit_code" in files,"wrong remote job")
    manifest = slot/(side+".sha256")
    if manifest.exists():
        check(listing==manifest.read_text(), "changed remote files")
    else:
        manifest.write_text(listing)
    directory = slot/side
    paths = slot/(side+".list")
    paths.write_text("".join(p+"\n" for p in files))
    transfer(side,str(directory)+"/",remote_dir+"/",fetch=True,listing=paths)
    for p,h in files.items():
        check(sha(directory/p)==h, "damaged transfer "+p)
    meta = directory/"meta"
    rc = int((meta/"exit_code").read_text())
    print("TRANSFER",work["job"],side,len(files),"remote_rc",rc,flush=True)
    if rc:
        return dict(side=side,exit_code=rc,manifest=sha(manifest))
    pid = read(meta/"process.json")
    check(int((meta/"python.rc").read_text())==0 and
          (meta/"identity").read_text().split()==[work["revision"], work["archive"],
          work["sides"][side],work["spec_sha256"],side,work["attempt"]] and
          pid["uuid"]==work["sides"][side] and pid["rev"]==work["revision"],
          "unexpected remote launch")
    return dict(side=side, exit_code=0, manifest=sha(manifest), **pid,
                end=(meta/"ended").read_text().strip())


def publish(a, slot, work):
    receipts = [receive(slot, side, work) for side in work["sides"]]
    if not (slot/"received.json").exists():
        write(slot/"received.json", receipts)
    check(receipts == read(slot/"received.json") and all(r["exit_code"]==0 for r in receipts),
          "failed endpoint or receipt mismatch")
    check(read(slot/"returned.json")["ok"], "inspect interrupted launcher before accepting any results")
    folder = a.root.joinpath(*a.job.split("_"))
    folder.mkdir(parents=True, exist_ok=True)
    deliver = [("train","train")] if a.train else [("model","inputs"),("sim","sim")]
    for side, name in deliver:
        src = slot/side/name
        dest = folder/name
        if not dest.exists():
            tmp = folder/("."+name+"_"+a.attempt)
            shutil.copytree(src, tmp, copy_function=os.link)
            tmp.rename(dest)
        for p in src.rglob("*"):
            if p.is_file():
                check(p.samefile(dest/p.relative_to(src)), "an unrelated job occupies "+str(dest))
    if not a.train:
        if not (folder/"job.json").exists():
            os.link(slot/"job.json", folder/"job.json")
        check(sha(folder/"job.json")==work["spec_sha256"],"wrong job spec")
    suffix = "train" if a.train else "eval"
    result = folder/(suffix+"_transfer.json")
    record = dict(job=work,receipts=receipts,slot=str(slot))
    if not result.exists():
        write(result,record)
    check(record==read(result),"conflicting transfer")
    print("FETCHED", folder, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["init","stage","start","fetch"])
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--job", choices=JOBS)
    p.add_argument("--train", action="store_true")
    p.add_argument("--hgpu", default="")
    p.add_argument("--lgpu", default="")
    p.add_argument("--attempt", default="01")
    p.add_argument("--candidate", default="01")
    p.add_argument("--accept-nvidia-eula", action="store_true")
    a = p.parse_args()
    a.root = a.root.resolve()
    orch = a.root/"orchestrator"
    if a.action == "init":
        orch.mkdir(exist_ok=True, parents=True)
        write(orch/"plan.json",jobs(a.root,git("rev-parse","HEAD")))
        return
    validate_plan(a.root)
    check(a.job and (not a.train or a.job in ("b_s2","b_s3")) and
          all(re.fullmatch("[0-9]{2}",v) for v in [a.attempt,a.candidate]), "invalid job")
    slot = attempt_dir(a)
    lock = "stage" if a.action=="stage" else (identity(a) if a.train or a.action=="fetch" else "sim")
    with (orch/(lock+".lock")).open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.action=="stage":
            stage(a)
            return
        work = read(slot/"deployment.json")
        check(work["run"]==a.root.name and work["job"]==identity(a) and work["attempt"]==a.attempt and
              work["spec_sha256"]==sha(slot/"job.json"),"wrong staged identity")
        if a.action=="start":
            launch(a, slot, work)
        else:
            publish(a, slot, work)


if __name__ == "__main__":
    main()
