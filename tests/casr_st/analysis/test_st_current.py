import pytest

from scripts.adaptive_audit.rollouts import noise_digest
from scripts.casr_st.analysis.core import TASK, ident
from scripts.casr_st.analysis.current import BENCHMARK, DIGESTS, SCOPE, terminal, verified_rows
from scripts.casr_st.analysis.tables import metrics


def test_approved_current_keeps_timeout_lift_without_inventing_events():
    model = dict(mode="NF_CUR", seed=1, parent_mode="NF", inference_git="c"*40, checkpoint_sha256="a"*64)
    entry = {k: str(v) for k, v in ident(("NF_CUR", 1, 9101)).items()}
    entry.update(dict.fromkeys(DIGESTS, "f"*64))
    entry.update(checkpoint_sha256=model["checkpoint_sha256"], revision=model["inference_git"],
                 benchmark_sha256=BENCHMARK, first_noise_sha256=noise_digest(TASK, 9101, 0), steps="552",
                 attempt="1", requests="138", lift_source="trajectory+score", reason="policy time limit",
                 correct_lift="1", target_lift_i="210", success="0")
    result = terminal(entry, model, None)
    assert result["status"] == "valid_timeout" and result["stage"] == SCOPE
    assert [(r["metric"], r["num"], r["den"]) for r in metrics([result], [])] == [
        ("success", 0, 1), ("correct_lift", 1, 1)]
    for field, value in [("mode", "V_CUR"), ("revision", "d"*40), ("target_lift_i", ""),
                         ("steps", "553"), ("lift_source", "unknown"), ("score_sha256", ""),
                         ("first_noise_sha256", "0"*64), ("reason", "shared task success monitor")]:
        with pytest.raises(ValueError):
            terminal(dict(entry, **{field: value}), model, None)


def test_current_cannot_read_unpinned_export(tmp_path):
    with pytest.raises(ValueError, match="approved release digest"):
        list(verified_rows(tmp_path, "", {}))
    (tmp_path / "SHA256SUMS").write_text("draft")
    with pytest.raises(ValueError, match="manifest changed"):
        list(verified_rows(tmp_path, "a"*64, {}))
