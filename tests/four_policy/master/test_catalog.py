import pytest

from scripts.four_policy.master.catalog import validate
from scripts.four_policy.master.plan import ALL, TRAIN, U, T


def example():
    rows, supplemental = [], []
    for i, k in enumerate(sorted({a[:3] for a in ALL})):
        t, m, s = k
        row = dict(task=t, method=m, train_seed=s, checkpoint_sha256=f"{i:064x}")
        rows.append(row)
        if k in TRAIN:
            supplemental.append(dict(row, weights_sha256=row["checkpoint_sha256"], sampler_seed=1000+s,
                                     initialization_sha256=f"init-{m}-{s}", stats_sha256=f"stats-{t}-{m}",
                                     order_sha256=f"sampler-{t}-{s}"))
    return rows, supplemental


def test_seven_new_models_are_matched_to_seventeen_existing_weights():
    rows, extra = example()
    validate(rows, extra)
    with pytest.raises(ValueError, match="count"):
        validate(rows[:-1], extra)
    rows[1]["checkpoint_sha256"] = rows[0]["checkpoint_sha256"]
    with pytest.raises(ValueError, match="reused weight"):
        validate(rows, extra)


@pytest.mark.parametrize("field,wrong", [
    ("initialization_sha256", "init-DP-VT-2"),
    ("order_sha256", "sampler-recog07-2"),
    ("sampler_seed", 1000),
    ("weights_sha256", "a"*64),
    ("stats_sha256", "other"),
])
def test_detect_changed_supplement_protocol(field, wrong):
    rows, extra = example()
    next(r for r in extra if r["task"] == T and r["train_seed"] == 1)[field] = wrong
    with pytest.raises(ValueError):
        validate(rows, extra)


def test_matched_univtac_sampler_order_within_seed():
    rows, extra = example()
    next(r for r in extra if r["task"] == U)["order_sha256"] = "different"
    with pytest.raises(ValueError, match="sample orders"):
        validate(rows, extra)
