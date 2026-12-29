"""Clock, visibility and hardware evidence for new ACT requests only."""
from __future__ import annotations

from collections import Counter

from adaptive_audit.latency import distribution
from paper_nf.B.common import NA, bit, by, check, index, read

from .ledger import ACT, SHA, TM


def validate_request(r, v, e, t):
    check(all(e[k] == r[k] == v[k] for k in ("book", "seed", "scene", "queue")), "ACT request identity")
    check(r["t"] == v["t"] == str(t) and r["prediction_sha256"] == v["prediction_sha256"]
          and SHA.fullmatch(v["prediction_sha256"]) and
          v["executed"] == r["executed"] == str(min(4, int(e["steps"])-t)), "ACT prefix")
    check(v["rgb_indices"] == v["touch_indices"] == f"[{t}]" and v["has_history"] == "0"
          and v["history_source_indices"] == "[]" and not v["history_supplies_position"]
          and v["mode"] == "act_tactile" and v["current"] in ("0", "1", "-1"), "ACT history")
    check(v["first_read_request_t"] == e["first_read_request_t"] and
          v["selection_request_t"] == e["selection_request_t"] and
          bit(v["at_selection"]) == (str(t) == e["selection_request_t"]), "ACT event clock")
    check(0 <= float(r["latency_ms"]) <= float(r["roundtrip_ms"]), "clock order")


def audit(frozen, episodes):
    new = {e["book"]: e for e in episodes if e["source"] == "new"}
    views = read(frozen / "act_current.csv.gz")
    packets = read(frozen / "external_requests.csv.gz")
    view_index = index(views, "book", "t")
    requests = index(packets, "book", "t")
    check({r["book"] for r in read(frozen / "current_hashes.csv")} == set(new), "view manifests")
    for book, e in new.items():
        check(e["task"] == TM and e["mode"] == ACT and int(e["requests"]) == (int(e["steps"])+3)//4, book)
        for t in range(0, int(e["steps"]), 4):
            validate_request(requests.pop((book, str(t))), view_index.pop((book, str(t))), e, t)
    check(not requests and not view_index, "extra packets")
    return views, packets


def visibility(views, episodes):
    for (q,), group in by(views, "queue").items():
        old = [e for e in episodes if e["queue"] == q and e["source"] == "reuse" and e["mode"] == ACT]
        filters = dict(all=lambda r: True, at_first_read=lambda r: bit(r["at_first_read"]),
                       turn=lambda r: bit(r["at_turn"]), first_turn=lambda r: bit(r["at_first_turn"]),
                       before=lambda r: r["phase"] == "before_selection",
                       before_after_read=lambda r: r["phase"] == "before_selection" and r["at_or_after_read"] == "1",
                       choice=lambda r: bit(r["at_selection"]), no_choice=lambda r: r["phase"] == "no_clear_selection",
                       after_choice=lambda r: r["phase"] == "after_selection")
        for k, keep in filters.items():
            subset = list(filter(keep, group))
            c = Counter(v["current"] for v in subset)
            yield dict(queue=q, mode=ACT, stratum=k, requests=len(subset),
                       episodes=len(by(subset, "book")), scenes=len(by(subset, "scene")),
                       current=c["1"], hidden=c["0"], unknown=c["-1"], history_only=NA,
                       history_status="no_history_input", unverified_old_episodes=len(old),
                       unverified_old_requests_all=sum(int(e["requests"]) for e in old))


def clocks(packets):
    for (q,), group in by(packets, "queue").items():
        worker = distribution([e["latency_ms"] for e in group], 200)
        rt = distribution([e["roundtrip_ms"] for e in group], 200)
        first = distribution([e["roundtrip_ms"] for e in group if e["t"] == "0"])
        yield dict(task=TM, group=q, mode=ACT, origin="paper_nf_20261229_210100",
                   clock="native_socket_roundtrip", status="new",
                   train_seeds="|".join(sorted({e["seed"] for e in group})), device="L20",
                   batch=1, episodes=len(by(group, "book")), manifest_params=95561545, n=rt["n"],
                   p50_ms=rt["p50"], p95_ms=rt["p95"], maximum_ms=rt["maximum"],
                   over_deadline=rt["over_deadline"], deadline_ms=200,
                   worker_p50_ms=worker["p50"], worker_p95_ms=worker["p95"],
                   worker_over_deadline=worker["over_deadline"], worker_mean_ms=worker["mean"],
                   roundtrip_other_mean_ms=rt["mean"]-worker["mean"],
                   episode_first_rtt_p50_ms=first["p50"], source="external_requests.csv.gz")
