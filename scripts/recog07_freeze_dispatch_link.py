"""Package the R4 Query transport separately and verify both ends after shutdown.

This command never grants, resets, trains or serves a policy. Only the final
Python entry in the locked L20 shell launcher is adapted in the separate copy.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from recog07_freeze_common import PROJECT, SCENES, require
from recog07_freeze_dispatch import atomic, key, read, result_dir, sha, valid_hash


RELEASE = "5c955150e9d96575e6262e9da30782acb9991f66"
SHELL = "a067d7ecad0fead9edf4aafc2a06681dd79de057ca70782e7465fd1e2814cae8"
LINK = "recog07_freeze_worker_link.py"
LAUNCH = "launch_link.sh"


def adapt(original):
    tail = b'exec "$py" -u "$code/scripts/recog07_freeze_rollout.py" "$@"\n'
    require(original.endswith(tail) and hashlib.sha256(original).hexdigest() == SHELL,
            "not the attested L20 launcher")
    return original[:-len(tail)] + (
        b'link="$(dirname "$(realpath "$0")")/recog07_freeze_worker_link.py"\n'
        b'echo "${CASR_LINK_SHA256:?}  $link" | sha256sum --quiet -c -\n'
        b'exec "$py" -u "$link" sim "$@"\n'
    )


def bundle(run, revision):
    require(valid_hash(revision, 40), "transport revision required")
    dest = run / "transport" / revision
    src = Path(__file__).resolve().parent
    dest.mkdir(parents=True, exist_ok=False)
    scripts = dest / "scripts"
    scripts.mkdir()
    atomic(scripts / LAUNCH, adapt((src / "recog07_freeze_rollout.sh").read_bytes()))
    atomic(scripts / LINK, (src / LINK).read_bytes())
    hashes = {"scripts/" + k: sha(scripts / k) for k in (LINK, LAUNCH)}
    atomic(dest / "manifest.json", dict(execution=RELEASE, transport=revision,
                                         simulator_launcher_sha256=SHELL, files=hashes))
    print(dest, sha(dest / "manifest.json"))


def verify(run, scene):
    """Bind the serving receipt to the accepted L20 reset and every logged response."""
    c = run / "control"
    k = key("R4", "query", scene)
    grant = read(c / "claims" / (k + ".json"))
    require(grant["git"] == RELEASE and grant["scene_seed"] == scene and
            grant["window"] == "R4" and grant["mode"] == "query" and
            valid_hash(grant["grant_id"], 32), "wrong link grant")
    folder = run / "rollout/link" / grant["grant_id"]
    trial = result_dir(run, "R4", "query", scene)
    ready = read(folder / "ready.json")
    success = read(folder / "completed.json")
    reset = read(trial / "reset_entered.json")
    completed = read(trial / "completed.json")
    deploy = c / "deploy_h200_R4-query-s0.json"
    deployed = read(deploy)
    require(ready == reset["worker"] and ready["device"] == deployed["gpu"] == "NVIDIA H200"
            and ready["deploy_sha256"] == sha(deploy) and deployed["passed"] is True
            and ready["link_sha256"] == sha(Path(__file__).with_name(LINK))
            and ready["grant_sha256"] == sha(c / "claims" / (k + ".json"))
            and ready["gpu"] != reset["gpu"] == grant["gpu"]
            and ready["host"] != reset["host"] == grant["host"]
            and ready["policy_sha256"] == deployed["policy_sha256"] == grant["policy_sha256"]
            and ready["grant_id"] == grant["grant_id"] == completed["grant_id"], "endpoint mismatch")
    require(success["passed"] is True and not (folder / "failed.json").exists()
            and all(success[k] == v for k, v in ready.items())
            and set(success["sha256"]) == {"requests.json", "ready.json", "start.json"}
            and all(sha(folder / k) == v for k, v in success["sha256"].items())
            and sha(folder / "start.json") == sha(c / "starts" / (k + ".json")) == reset["start_sha256"]
            and sha(folder / "requests.json") == sha(trial / "requests.json")
            == completed["sha256"]["requests.json"]
            and success["requests"] == len(read(trial / "requests.json")) == (completed["steps"]+3)//4,
            "transport receipt or prediction history mismatch")
    name = "link_" + k
    require((c / "leases" / name / "exitcode").read_text().strip() == "0" and
            ("LINK_CONFIRMED " + sha(folder / "completed.json") + " " + str(success["requests"]))
            in (c / "logs" / (k + ".log")).read_text(errors="replace"), "no end-to-end acknowledgement")
    return sha(folder / "completed.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--bundle")
    op.add_argument("--verify", type=int, choices=SCENES)
    args = p.parse_args()
    run = args.run.resolve()
    require(run.name == PROJECT, "wrong run")
    if args.bundle:
        bundle(run, args.bundle)
    else:
        print(verify(run, args.verify))


if __name__ == "__main__":
    main()
