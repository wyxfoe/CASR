"""A shared reset can still produce two different camera packets."""
import pytest

import adaptive_first_packet as pc


def fixture():
    labels = [dict(queue="T1", task=pc.TM, seed="0", scene="9000", mode=mode,
                   receipt_sha256=signature*64, checkpoint_sha256=signature*64)
              for mode,signature in (("NF","a"), ("V","b"))]
    inputs = [dict(r, state="0"*64, rgb=rgb*64, noise="c"*64, touch="2"*64, predicted="f"*64)
              for r,rgb in zip(labels,("d","e"))]
    resets = [dict(queue="T1", seed="0", scene="9000", a="V", b="NF", matched_plans="2",
                   matches_reset="True")]
    return labels, inputs, resets


def test_physical_and_sensor_identity_are_separate():
    records = pc.compare(*fixture())
    assert pc.summarize(records) == [dict(queue="T1",contrast="NF-V", n=1,
                                          physical=1, state=1, rgb=0, noise=1, touch=1, predicted=1)]


@pytest.mark.parametrize("kind", ["mode","scene","noise","receipt_sha256","checkpoint_sha256","rgb",
                                   "repeat","missing","reverse"])
def test_reject_wrong_key_and_unverified_digests(kind):
    labels, inputs, resets = fixture()
    if kind == "repeat":
        inputs[1] = inputs[0]
    elif kind == "missing":
        resets.clear()
    elif kind == "reverse":
        resets.append(dict(resets[0],a="NF",b="V"))
    elif kind in {"mode","scene"}:
        labels[0][kind] = "../unknown"
    else:
        inputs[0][kind] = "invalid" if kind=="rgb" else "9"*64
    with pytest.raises(ValueError):
        pc.compare(labels,inputs,resets)
