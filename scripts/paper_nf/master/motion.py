"""Carry the original command envelope checks and post-step tracking clocks into the table."""
from statistics import median

from paper_nf.B.common import ADAPTIVE, NA, bit, by, check, index, read


def commands(episodes, sealed):
    refs = index(read(sealed), "queue", "mode", "seed", "scene")
    keep = ("discontinuities", "first_jump_t", "peak_joint_step_mrad", "peak_l2_step_mrad",
            "finger_mae_mm", "opening_mae_mm")
    for e in episodes:
        if e["queue"] == "U1":
            continue
        if e["protocol_id"] == ADAPTIVE:
            key = e["queue"], e["mode"], e["seed"], e["scene"]
            source = refs[key]
            check(source["trajectory_sha256"] == e["trajectory_sha256"], key)
            e.update({k: source[k] for k in keep})
        clear = bool(bit(e["continuous"]))
        check(clear == (int(e["discontinuities"]) == 0) == (e["first_jump_t"] in ("", NA)),
              "inconsistent motion labels")
        check(clear or 0 <= int(e["first_jump_t"]) < int(e["steps"]), "movement clock")
    for (q, mode), part in by(episodes, "queue", "mode").items():
        if q == "U1":
            continue
        for seed in ("all", *sorted({e["seed"] for e in part})):
            records = [e for e in part if seed in ("all", e["seed"])]
            failed = [e for e in records if bit(e["continuous"]) == 0]
            row = dict(queue=q, mode=mode, seed=seed, episodes=len(records), discontinuous=len(failed),
                       first_at_t0=sum(e["first_jump_t"] == "0" for e in failed),
                       first_after_t0=sum(int(e["first_jump_t"]) > 0 for e in failed))
            for key in ("discontinuities", "peak_joint_step_mrad", "peak_l2_step_mrad",
                        "arm_mae_mrad", "finger_mae_mm", "opening_mae_mm"):
                row["median_"+key] = median(float(e[key]) for e in records)
            yield row
