"""Independent checks of the distributed CSVs and editable figures using only the standard library."""
import argparse
import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    for group in ("inputs", "increment", "history", "figures"):
        folder = root / group
        manifest = folder / "SHA256SUMS"
        assert (folder / "READY").read_text().strip() == f"{digest(manifest)}  SHA256SUMS"
        for line in manifest.read_text().splitlines():
            sha, name = line.split("  ")
            assert digest(folder / name) == sha, name
    h = root / "history"
    episodes = read(h / "history_events.csv")
    assert len(episodes) == len({r["key"] for r in episodes}) == 600
    assert Counter(r["queue"] for r in episodes if r["success"] == "1") == {"T1": 47, "T2": 153}
    req = read(h / "history_requests.csv.gz")
    assert len(req) == len({(r["key"], r["t"]) for r in req}) == 66913
    assert Counter(r["source"] for r in req) == {"original": 21358, "increment": 1656, "unannotated": 43899}
    assert all(r["phase"] == "no_choice" and r["mode"] == "NF" for r in req if r["source"] == "increment")
    assert all(r["mask"] == "0" and r["past_distinct"] == "0" for r in req if r["t"] == "0")
    assert all(r["past_distinct"] == "0" for r in req if r["mode"] == "NH")
    nf = [r for r in req if r["mode"] == "NF"]
    turns = read(h / "history_turns.csv")
    choices = read(h / "history_choices.csv")
    assert len(turns) == 652 and len(choices) == 510
    assert {(r["key"], r["t"]) for r in turns} == {(r["key"], r["t"]) for r in req if r["turn_event"]}
    assert {(r["key"], r["t"]) for r in choices} == {(r["key"], r["t"]) for r in req if r["choice"]}
    for queue, expected in (("T1", (582, 14, 2, 1, 10, 6, 276, 0, 17, 17, 1, 13, 12, 2)),
                            ("T2", (1282, 78, 10, 6, 58, 34, 1380, 35, 60, 54, 18, 35, 34, 10))):
        before = [r for r in nf if r["queue"] == queue and r["phase"] == "before"]
        hits = [r for r in before if r["current"] == "0" and r["visible_past"]]
        extra = [r for r in nf if r["queue"] == queue and r["phase"] == "no_choice"]
        turn = [r for r in turns if r["mode"] == "NF" and r["queue"] == queue]
        choice = [r for r in choices if r["mode"] == "NF" and r["queue"] == queue]
        actual = (len(before), len(hits), len({r["key"] for r in hits}), len({r["scene"] for r in hits}),
                  sum(r["after_read"] == "1" for r in hits), sum(bool(r["matched_in_window"]) for r in hits),
                  len(extra), sum(r["position"] == "history_only" for r in extra),
                  len(turn), sum(r["current"] == "1" for r in turn), sum(bool(r["prior_frame"]) for r in turn),
                  len(choice), sum(r["current"] == "1" for r in choice), sum(bool(r["prior_frame"]) for r in choice))
        assert actual == expected, (queue, actual)
        for r in turn + choice:
            assert r["position"] in ("current", "unknown")
            if r["prior_frame"]:
                assert int(r["t"]) - int(r["prior_frame"]) > 31
            shared = set(filter(None, r["matched_pair_frames"].split("|"))) & set(r["earlier_pair_frames"].split("|"))
            assert bool(shared) == (r["same_pair_in_window"] == "1")
        assert all(r["last_tick_outside_window"] == "1" and not r["matched_in_window"] for r in turn)
        assert sum(r["same_pair_in_window"] == "1" for r in choice) == 1
    assert {(r["scene"], r["seed"], r["t"]) for r in choices if r["mode"] == "NF" and r["shared_pairs"]} == {
        ("9003", "0", "236"), ("9104", "1", "64")}
    selected = [(r["scene"], r["seed"]) for r in read(h / "case_selection.csv") if r["mode"] == "NF"]
    assert selected == [("9106", "1"), ("9104", "1"), ("9100", "1"), ("9100", "2"), ("9102", "0"), ("9100", "2")]
    for item in read(root / "figures/figure_index.csv"):
        assert digest(h / item["source"]) == item["sha256"]
        svg = ElementTree.parse(root / "figures" / item["editable"])
        assert svg.findall(".//{*}text") and not svg.findall(".//{*}image")
        pdf = (root / "figures" / item["vector"]).read_bytes()
        assert pdf.startswith(b"%PDF") and b"/Subtype /Image" not in pdf
        assert (root / "figures" / item["preview"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    print("Verified 600 episodes, 66,913 requests, 652 turns, 510 choices and two vector figures.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without Python optimizations")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    verify(parser.parse_args().root)
