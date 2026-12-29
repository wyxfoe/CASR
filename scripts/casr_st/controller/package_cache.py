"""Stage the original encoder provenance check inside the build-only source bundle."""
import argparse
from pathlib import Path
import subprocess

from adaptive_plan import require, sha

CALIBRATION = "39f7af82e37468f95ee40788b2106f38d14883d3"


def stage(target, ref):
    target = Path(target)
    require(not target.exists() and len(ref)==40, "new immutable build snapshot required")
    target.mkdir(parents=True)
    archive = target.with_suffix(".tar")
    with archive.open("xb") as f:
        subprocess.run(["git","archive",ref,"scripts","tacloop"],stdout=f,check=True)
    subprocess.run(["tar","xf",str(archive),"-C",str(target)],check=True)
    # Only the provenance-pinned v1 encoder is used when validating the source sensor.
    path = "scripts/train_policy.py"
    original = subprocess.check_output(["git","show",CALIBRATION+":"+path])
    require(b"adaptive_v1" not in original and b"adaptive_v1" in (target/path).read_bytes(),
            "unexpected source versions")
    (target/path).write_bytes(original)
    (target/"cache_origin").write_text(f"{ref} {sha(archive)}\n{CALIBRATION} {path} {sha(target/path)}\n")
    members = sorted(p for p in target.rglob("*") if p.is_file())
    listing = target/"source.sha256"
    listing.write_text("".join(f"{sha(p)}  ./{p.relative_to(target)}\n" for p in members))
    print(sha(listing))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("ref")
    stage(**vars(parser.parse_args()))
