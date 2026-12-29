"""Opt-in Recog 07 ablations. Never extends the adaptive_v1 registry or reserves a legacy key."""
PARENT = {"V_CUR": "V", "NF_CUR": "NF", "NF_SHARED": "NF", "NF_POST": "NF"}
CURRENT = ("V_CUR", "NF_CUR")
ORDER = ("V_CUR", "V", "NF_CUR", "NF_SHARED", "NF_POST", "NF")
SCENES = (*range(9000, 9005), *range(9100, 9115))
PARAMETERS = {"V": 23203977, "NF": 24124170}
TASK = "recog07"


def parent(mode):
    return PARENT.get(mode, mode)


def current_only(mode):
    return mode == "NH" or mode in CURRENT


def config(mode):
    base = PARENT[mode]
    return dict(ablation=mode, parent_mode=base, read_second="present" if mode in CURRENT else "strict_past",
                tactile=("none" if base == "V" else "block_mean_query" if mode == "NF_SHARED" else "per_position"),
                injection="none" if base == "V" else "after_read" if mode == "NF_POST" else "in_query",
                instant=False, direct=False, invalid="masked_before_norm_and_after_gate")
