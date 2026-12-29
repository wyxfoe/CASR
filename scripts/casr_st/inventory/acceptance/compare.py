"""Optional read-only CSV comparison against independently produced tables."""
import math

from scripts.paper_nf.F.common import read_csv

from ..identity import require
from .common import POSE, keyed, present
from .validate import EVENT_FIELDS

KEYS = {"models": ("mode", "seed"), "per_episode": ("mode", "seed", "scene"),
        "per_seed": ("mode", "seed"), "stage_metrics": ("mode", "seed", "metric"),
        "paired_effects": ("contrast", "seed", "metric", "subset"),
        "paired_lifts": ("contrast", "seed", "metric", "subset", "lift")}
EXTRA = {
    "models": {"preflight_sha256", "acceptance_sha256", "windows", "source_sha256", "resume_sha256",
               "validation_ids_sha256", "validation_target_sha256", "weight_evidence"},
    "stage_metrics": {"unobserved"},
}
TRIAL = set("""task source status parent_mode visual_sampling spatial_rule queue attempt success
steps reason stage requests target_slot target_lift_i correct_lift geometry_i released_i stable_i
placement correct_lift_without_success receipt_sha256 checkpoint_sha256 revision score_sha256 scorer_sha256
video_sha256 rollout_config_sha256 first_noise_sha256 first_rgb_sha256 trajectory_sha256 plans_sha256
goals_sha256 results_sha256 requests_sha256 frames_sha256 early_target target_given_read selection_timing""".split())
TRIAL.update(POSE)
TRIAL.update(EVENT_FIELDS)


def same(value, cell):
    if value is None:
        return cell == ""
    if type(value) is float:
        return bool(cell) and math.isclose(value, float(cell), abs_tol=1e-10, rel_tol=1e-12)
    return str(value) == cell


def compare_tables(folder, tables):
    counts = {}
    for name, key in KEYS.items():
        path = folder / (name+".csv")
        require(present(path), f"missing table {name}")
        rows = tables[name]
        required = TRIAL if name == "per_episode" else set(rows[0])-EXTRA.get(name, set())
        actual = keyed(read_csv(path, required=required.union(key)), key)
        expected = {tuple(str(r[k]) for k in key): r for r in rows}
        require(actual.keys() == expected.keys(), f"{name} key coverage mismatch")
        cells = 0
        for k, row in expected.items():
            observed = actual[k]
            for column in (row.keys() & observed.keys()) | required:
                require(same(row.get(column), observed[column]), f"{name} {k} mismatch in {column}")
                cells += 1
        counts[name] = dict(rows=len(rows), cells=cells)
    return counts
