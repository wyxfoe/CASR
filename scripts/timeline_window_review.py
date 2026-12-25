"""Merge frozen independent image judgements without assigning ambiguous labels."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from timeline_window_protocol import read, require, rows, table

PANELS = {"recog": (15, 540), "fr3": (21, 252), "fr3_extra": (5, 60)}


def combine(root):
    seen, result = set(), []
    for panel, (n_clips, n_cells) in PANELS.items():
        answers = read(root / panel / "answers.json")
        data = rows(root / panel / "review.csv")
        domain = panel.split("_")[0]
        require(len(answers) == n_clips and len(data) == n_cells and
                set(answers) == {r["alias"] for r in data}, f"missing items in {panel}")
        require(not seen.intersection(answers), "duplicate audit clip")
        seen.update(answers)
        keys = Counter((r["alias"], r["event_id"], r["level"], r["offset"], r["view"], r["cue"])
                       for r in data)
        require(len(keys) == n_cells and
                set(Counter(k[0] for k in keys).values()) == {n_cells // n_clips},
                "duplicate or incomplete audit grid")
        for r in data:
            pair = {r["team"], r["independent"]}
            require(r["domain"] == domain and pair <= {"0", "1", "?"} and
                    r["level"] in ("visible", "raw_visible") and
                    r["offset"] in ("-31", "-13", "0"), "invalid audit axes")
            agree = len(pair) == 1 and "?" not in pair
            require((r["comparison"] == "agree") == agree, "unresolved judgement")
            result.append(dict(panel=panel, **r, resolution="agreed" if agree else "unknown",
                               reason="consistent" if agree else
                               "limited_visual_support" if "?" in pair else "disagreement"))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--independent", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    summary = combine(a.independent)
    table(a.out, summary)
    print(Counter((r["panel"], r["reason"]) for r in summary))
