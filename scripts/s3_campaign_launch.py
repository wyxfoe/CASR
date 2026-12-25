"""Master-only one-shot S3 dispatcher. Retains the existing SSH, socketpair, GPU and Isaac locks.

A phase may be pinned once. Frozen snapshots are shared by both policies. No daemons,
automatic retries or job discovery by directory order. Use 'fetch' after a disconnect.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp

import campaign_launch as legacy
from campaign_shared import digest
from campaign_shared_plan import read, sha, write
from casr_stdio import joined
from s3_campaign_contract import (JOBS, job_spec, read_train, require, train_spec,
                                  verify_receipt, vision_job)
from s3_campaign_plan import STAGES, check_protocol, freeze_protocol, pin


def register_offline_host():
    # Called only from this CLI process. The offline peer uses the model filesystem,
    # with its own role, UUID lock, staging path, receipt, and stdout.
    require(legacy.BASES.setdefault("probe", legacy.BASES["model"]) == legacy.BASES["model"],
            "probe host does not share the sealed model inputs")


def name(phase, task):
    require(phase in ("train","eval","probe") and
            task in (STAGES if phase == "probe" else JOBS), "job not authorized")
    return dict(train="train_", eval="", probe="probe_")[phase] + task


def stage_dir(root, phase, task):
    return root/"orchestrator"/"jobs"/name(phase, task)/"01"


def get_pin(root, phase):
    p = read(root/"orchestrator"/(phase+"_pin.json"))
    return pin(root, phase, p["git"], p["archive"])


def bind(root, phase, evidence):
    rev, blob, _ = legacy.freeze(root)
    if phase == "train":
        freeze_protocol(root, evidence, rev, blob)
    else:
        check_protocol(root)
        pin(root,phase,rev,blob)
    print("PIN", phase, rev, blob)


def endpoints(phase, hgpu, lgpu):
    return {"model": hgpu, "sim": lgpu} if phase == "eval" else {phase: hgpu}


def transfer_record(root, phase, task):
    slot = stage_dir(root, phase, task)
    work = read(slot/"deployment.json")
    rows = read(slot/"received.json")
    proof = get_pin(root, phase)
    require(work["run"] == root.name and work["job"] == name(phase, task) and
            work["revision"] == proof["git"] and work["archive"] == proof["archive"] and
            work["spec_sha256"] == sha(slot/"job.json") and
            read(slot/"returned.json")["ok"] and len(rows) == len(work["sides"]) and
            {r["side"] for r in rows} == set(work["sides"]) and
            all(r["exit_code"] == 0 and work["sides"][r["side"]] == r["uuid"] and
                r["rev"] == work["revision"] and r["manifest"] == sha(slot/(r["side"]+".sha256"))
                for r in rows), "unverified source, return code, UUID, or transfer")
    return work, rows


def verified_model(root, task):
    mode = JOBS[task]
    slot = stage_dir(root, "train", task)
    work, (peer,) = transfer_record(root, "train", task)
    train = read_train(slot/"job.json")
    folder = root/"train"/mode/"01"/"train"
    require(train == train_spec(root.name, task, work["revision"]), "wrong trained task")
    deploy = get_pin(root, "eval")
    job = job_spec(root.name, task, deploy["git"], sha(folder/"policy.pt"), work["revision"])
    verify_receipt(folder, job)
    m = read(folder/"manifest.json")
    done = read(folder/"completed.json")
    p = check_protocol(root)
    require(done["job"] == train and done["order"] == train["order"] and done["steps"] == 8000
            and m["params"] == p["params"] and m["pid"] == peer["pid"] and
            m["index"] == p["index"] and m["split_names"] == p["split_names"] and
            digest(m["initial_sha256"]) == p["initialization"] and
            all(sha(folder/k) == v for k,v in done["sha256"].items()),
            "inconsistent training evidence")
    return job


def spec(root, phase, task):
    check_protocol(root)
    rev = get_pin(root, phase)["git"]
    if phase == "train":
        return train_spec(root.name, task, rev)
    if phase == "eval":
        return verified_model(root, task)
    if task in ("vision0", "vision-rest"):
        return vision_job()
    return verified_model(root, "s3_"+task)


def stage(root, phase, task, hgpu, lgpu):
    slot = stage_dir(root, phase, task)
    frozen = get_pin(root, phase)
    revision, archive = frozen["git"], frozen["archive"]
    snapshot = root/"orchestrator"/"archives"/revision
    require(sha(snapshot/"source.tar") == archive, "local archive mismatch")
    job = spec(root,phase,task)
    sides = endpoints(phase,hgpu,lgpu)
    for side, uuid in sides.items():
        legacy.check_device(side,uuid)
    slot.mkdir(parents=True, exist_ok=False)
    write(slot/"job.json",job)
    work = dict(run=root.name, job=name(phase,task), attempt="01", candidate="01",
                stage=legacy.now(), revision=revision, archive=archive, phase=phase,
                spec_sha256=sha(slot/"job.json"), sides=sides)
    for side in sides:
        legacy.deploy(side, root.name, snapshot, revision, archive)
        dest = legacy.job_remote(side,work)
        legacy.remote(side, f"mkdir -p {dest.rsplit('/',1)[0]}; mkdir {dest}")
        legacy.transfer(side,slot/"job.json",dest+"/job.json")
        legacy.remote(side, f"echo '{work['spec_sha256']}  {dest}/job.json' | sha256sum --quiet -c -")
    write(slot/"deployment.json",work)
    print("STAGED",work["job"],revision,archive)


def assert_slot(root,phase,task):
    slot = stage_dir(root,phase,task)
    w = read(slot/"deployment.json")
    pinned = get_pin(root,phase)
    require((w["phase"], w["job"], w["run"], w["attempt"], w["candidate"]) ==
            (phase, name(phase,task), root.name, "01", "01") and
            w["revision"] == pinned["git"] and w["archive"] == pinned["archive"] and
            w["spec_sha256"] == sha(slot/"job.json") and
            read(slot/"job.json") == spec(root,phase,task) and
            set(w["sides"]) == set(endpoints(phase,None,None)), "staged identity changed")
    return slot,w


def start(root,phase,task,license_ok):
    slot,w = assert_slot(root,phase,task)
    require(not (slot/"started.json").exists(), "started previously, check remote state")
    if phase == "eval":
        require(license_ok, "missing Kit agreement")
    if phase == "probe" and task != "vision0":
        prior = "vision0" if task == "vision-rest" else "vision-rest"
        transfer_record(root,"probe",prior)
    commands, devices = {}, {}
    for side,uuid in w["sides"].items():
        devices[side] = legacy.check_device(side,uuid)
        path = f"{root.name}/sources/{w['archive']}/scripts/s3_campaign_peer.sh"
        argv = ["bash",path,side,root.name,task,w["attempt"],w["revision"],w["archive"],
                uuid,w["spec_sha256"],w["candidate"]]
        if side == "sim":
            argv.append("--accept-nvidia-eula")
        # The existing stdin/stdout protocol uses a new local socketpair, no shared TCP port.
        fds = "exec 3<&0 4>&1 1>&2; " if phase=="eval" else ""
        commands[side] = legacy.connect(side)+[f"{fds}cd {legacy.BASES[side]} && exec "+shlex.join(argv)]
    write(slot/"started.json",dict(start=legacy.now(), pid=os.getpid(), devices=devices,
                                   commands={s:v[-1] for s,v in commands.items()}))
    ok = False
    try:
        if phase == "eval":
            joined(commands["model"],commands["sim"])
        else:
            sp.run(commands[phase],check=True)
        ok = True
    finally:
        write(slot/"returned.json",dict(end=legacy.now(),ok=ok))
    print("RETURNED",w["job"],ok)


def probe_transfer(root,slot):
    """One immutable snapshot per stage, transfer only new artifacts of the shared draw set."""
    p = f'{legacy.BASES["model"]}/{root.name}/probe/records'
    listing = legacy.remote("model",f"""cd {p}
set -o pipefail
find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum""")
    folder = root/"probe"/"records"
    folder.mkdir(parents=True, exist_ok=True)
    files, new = {}, []
    for line in listing.splitlines():
        h, rel = line.split("  ./",1)
        require(re.fullmatch("[a-f0-9]{64}",h) and not rel.startswith("/") and
                ".." not in Path(rel).parts and rel not in files, "unexpected offline path")
        files[rel] = h
        if (folder/rel).exists():
            require(sha(folder/rel) == h, "an existing offline record changed: "+rel)
        else:
            new.append(rel)
    require(files, "offline stage yielded no files")
    ledger = slot/"records.sha256"
    if not ledger.exists():
        ledger.write_text(listing)
    require(ledger.read_text() == listing, "fetch the same commit of the offline records")
    if new:
        paths = slot/"records.list"
        paths.write_text("".join(r+"\n" for r in new))
        legacy.transfer("model",str(folder)+"/",p+"/",fetch=True,listing=paths)
    require(all(sha(folder/k)==v for k,v in files.items()),"offline sync failed")
    print("OFFLINE",len(files),"added",len(new))


def fetch(root,phase,task):
    slot,w = assert_slot(root,phase,task)
    receipts = [legacy.receive(slot,side,w) for side in w["sides"]]
    if not (slot/"received.json").exists():
        write(slot/"received.json",receipts)
    require(receipts == read(slot/"received.json"),"conflicting receipt")
    transfer_record(root,phase,task)
    if phase=="probe":
        probe_transfer(root,slot)
        return
    folder = root/phase/JOBS[task]/"01"
    folder.mkdir(exist_ok=True,parents=True)
    deliver = [("train","train")] if phase=="train" else [("model","inputs"),("sim","sim")]
    for side, part in deliver:
        src = slot/side/part
        dest = folder/part
        if not dest.exists():
            tmp = folder/("."+part+"_receiving")
            shutil.copytree(src,tmp,copy_function=os.link)
            tmp.rename(dest)
        for file in src.rglob("*"):
            if file.is_file():
                require(file.samefile(dest/file.relative_to(src)), "unrelated output")
    if not (folder/"job.json").exists():
        os.link(slot/"job.json",folder/"job.json")
    require(sha(folder/"job.json") == w["spec_sha256"], "unexpected published job")
    path = folder/(phase+"_transfer.json")
    record = dict(job=w, receipts=receipts, slot=str(slot))
    if not path.exists():
        write(path,record)
    require(read(path)==record,"transfer conflict")
    print("FETCHED",folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("pin","stage","start","fetch"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--phase", choices=("train","eval","probe"), required=True)
    p.add_argument("--job")
    p.add_argument("--hgpu", default="")
    p.add_argument("--lgpu", default="")
    p.add_argument("--accept-nvidia-eula", action="store_true")
    a = p.parse_args()
    if a.phase == "probe":
        register_offline_host()
    root = a.root.resolve()
    require(re.fullmatch(r"uni_[0-9]{8}_[0-9]{6}",root.name), "invalid run")
    orch = root/"orchestrator"
    if a.action == "pin":
        with (orch/"stage.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            bind(root,a.phase,Path(os.environ["CASR_EVIDENCE_REPO"]).resolve())
        return
    k = name(a.phase,a.job)
    guard = ("stage" if a.action=="stage" else "isaac" if a.phase=="eval" else
             "draws" if a.phase=="probe" else k)
    with (orch/(guard+".lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action == "stage":
            stage(root,a.phase,a.job,a.hgpu,a.lgpu)
        elif a.action == "start":
            start(root,a.phase,a.job,a.accept_nvidia_eula)
        else:
            fetch(root,a.phase,a.job)


if __name__ == "__main__":
    main()
