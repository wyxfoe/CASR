"""Faults in evidence joins and media chronology must block publication."""
import pytest

from campaign_shared_plan import sha
from s3_campaign_contract import LABELS, MODES, PAD
from s3_campaign_gallery import compare_inputs, origin, validate
from s3_campaign_publish import public_timeline, verify_pair
from s3_campaign_report import check_probes, keyed, pair_rows
from s3_campaign_score import table


def paired():
    acts, scores = {}, {}
    for scene, choice in LABELS.items():
        for mode in MODES:
            k = (mode, str(scene))
            shared = dict(mode=mode, scene=str(scene), goal=PAD[choice], weights_sha256=mode)
            acts[k] = dict(shared, dj7_mrad_8="-4")
            scores[k] = dict(shared, choice=choice, online_plan_j7_8_mrad="-4" if mode=="vision" else "0.5",
                             axis8="0.9", axis16="-10.8", delta2="-11.7", first_pad="green",
                             first_pad_state="35", success="0", strict_all="1", joint="0", steps="300")
    return scores, acts


def test_directions_keep_command_and_object_signs_separate():
    rows = pair_rows(*paired())
    assert len(rows) == 15
    assert all(r["offline"] == "orange" and r["axis8"] > 0 and r["axis16"] < 0 for r in rows)
    assert all(r["online"] == "undetermined" for r in rows if r["mode"] != "vision")


@pytest.mark.parametrize("key,value", [("weights_sha256", "query"),
                                        ("goal", "green"), ("online_plan_j7_8_mrad", "-4.1")])
def test_broken_vision_pair(key, value):
    scores, actions = paired()
    scores[("vision","8801")][key] = value
    with pytest.raises(ValueError):
        pair_rows(scores, actions)


def test_repeated_key_even_with_right_number_of_rows(tmp_path):
    path = tmp_path/"sheet.csv"
    table(path, [dict(mode="query", scene="8800")] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        keyed(path, "mode scene", 2)


def test_original_noise_block_is_not_an_independent_draw(tmp_path):
    samples, audit, summaries = [], [], []
    for scene in LABELS:
        for mode in MODES:
            key = dict(mode=mode, scene=scene)
            summaries.append(dict(key, orange_count=32, green_count=0, undetermined_count=0,
                                  q1_mrad=-2, median_mrad=-2, q3_mrad=-2))
            for draw in range(32):
                d = dict(key, draw=draw, eps_sha256=f"{scene}_{draw}")
                samples.append(dict(d, dj7_mrad_8=-2, dj7_mrad_16=2, direction_8="orange",
                                    direction_16="green", target_match_8=int(LABELS[scene]=="rough")))
                audit.append(dict(d, j8=-2, j16=2, side="orange", tail="green",
                                  correct=int(LABELS[scene]=="rough")))
    for name, data in (("noise_draws", samples), ("noise_summary", summaries), ("directions", audit),
                       ("initial_actions", samples[::32])):
        table(tmp_path/(name+".csv"), data)
    assert len(check_probes(tmp_path, tmp_path)) == 15
    (tmp_path/"initial_actions.csv").unlink()
    samples[0]["eps_sha256"] = "mismatch"
    table(tmp_path/"initial_actions.csv", samples[::32])
    with pytest.raises(ValueError, match="reused"):
        check_probes(tmp_path, tmp_path)


def test_source_clock_and_archive_match(tmp_path):
    source = tmp_path/"source"
    source.write_bytes(b"fixture")
    r = dict(scene="8801", mode="vision", first_pad="orange", first_pad_state="31", success="1",
             trace_sha256="T", result_sha256="R", run_id="old", job_id="b_s3", attempt="01")
    raw = dict(r, terminal_state="31", frames="32", fps="60", source=str(source), source_sha256=sha(source))
    assert origin(raw, dict(r, steps="31")) == 31
    with pytest.raises(ValueError, match="clock"):
        origin(dict(raw, frames="31"), dict(r, steps="31"))
    with pytest.raises(ValueError, match="mismatched|unmatched"):
        origin(dict(raw, success="0"), dict(r, steps="31"))
    source.write_bytes(b"fixture2")
    with pytest.raises(ValueError, match="archive"):
        origin(raw, dict(r, steps="31"))


def test_sync_includes_longest_and_preserves_first_error():
    meta = dict(scene=8801, state_hz=60, input_hashes=[])
    sources = {}
    for mode, steps in zip(MODES, (300, 50, 58)):
        meta["input_hashes"].append(dict(mode=mode, steps=steps, rgb_zip=mode, result=mode,
                                         first_green=32, first_orange=49))
        sources[(mode, "8801")] = dict(terminal_state=str(steps), source_sha256=mode,
                                      result_sha256=mode, first_pad_state="32", first_pad="green")
    assert compare_inputs(meta, 8801, sources) == 300
    with pytest.raises(ValueError, match="panel"):
        compare_inputs(dict(meta, input_hashes=meta["input_hashes"][::-1]), 8801, sources)
    sources[("query", "8801")]["first_pad"] = "orange"
    with pytest.raises(ValueError, match="first pad"):
        compare_inputs(meta, 8801, sources)


def test_offline_index_must_contain_all_media_locally(tmp_path):
    titles = [str(i)+".mp4" for i in range(19)]
    for title in titles:
        (tmp_path/title).touch()
    page = tmp_path/"index.html"
    html = "".join(f'<video src="{title}"></video>' for title in titles)
    page.write_text(html)
    validate(tmp_path, titles)
    page.write_text(html+'<a href="../unrelated">x</a>')
    with pytest.raises(ValueError, match="external"):
        validate(tmp_path, titles)


def test_dual_reports_can_only_disagree_on_the_movie_path(tmp_path):
    left, right = tmp_path/"first", tmp_path/"second"
    for root in (left, right):
        root.mkdir()
        video = root/"v"
        video.write_bytes(b"movie")
        data = [dict(scene=s, mode=m, path=str(video), sha256=sha(video)) for s in LABELS for m in MODES]
        table(root/"videos.csv", data)
    assert verify_pair(left, right, 1) == ["videos.csv"]
    (right/"v").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_pair(left, right, 1)


def test_public_receipts_do_not_include_machine_names_or_physical_ids():
    jobs = [dict(gpu="GPU-2", role="probe", job_id=str(k)) for k in range(4)]
    for idx, mode in enumerate(("parallel", "query")):
        jobs.extend([dict(gpu=f"GPU-{idx}", role="train", job_id="train_s3_"+mode),
                     dict(gpu=f"GPU-{idx}", role="model", job_id="s3_"+mode),
                     dict(gpu="GPU-3", role="sim", job_id="s3_"+mode)])
    raw = [dict(row, host="private", pid=5, exit_code="0") for row in jobs]
    out = public_timeline(raw, {})
    assert all("host" not in row and "pid" not in row and not row["gpu"].startswith("GPU-") for row in out)
    raw[-1]["gpu"] = "GPU-0"
    with pytest.raises(ValueError, match="changed"):
        public_timeline(raw, {})
