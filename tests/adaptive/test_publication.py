"""Public counts must not confuse missing cases, a tie and an observed failure."""
import csv
import gzip
import hashlib
from importlib import import_module
import json
from pathlib import Path

import pytest


@pytest.fixture
def pub(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return import_module("adaptive_publication")


def test_counts_and_empty_bounds(pub):
    assert pub.fraction(dict(x_num="0",x_den="0"),"x")=="N/A"
    assert pub.fraction(dict(x_num="0",x_den="2"),"x",True)=="0/2 (0.0%)"
    assert pub.ci(dict(ci95_low_pp="0",ci95_high_pp="0"))=="[0.0, 0.0]"
    assert pub.ci(dict(ci95_low_pp="",ci95_high_pp=""))=="N/A"
    assert pub.wtl(dict(pairs="0"))=="N/A"
    with pytest.raises(ValueError):
        pub.fraction(dict(x_num="4",x_den="3"),"x")
    assert pub.pct("0")=="0.0%" and pub.pct("")=="N/A"


def test_paper_escapes_and_keys(pub):
    code=pub.tex_table("Header","x",["A","95% CI"],[["1/3","33.3%"]],"Note")
    for token in (r"\toprule",r"\midrule",r"\bottomrule",r"95\% CI",r"33.3\%"):
        assert code.count(token)==1
    assert r"\\%" not in code
    with pytest.raises(ValueError):
        pub.tex_table("Header","x",["A","B"],[["1/3"]],"Note")
    with pytest.raises(ValueError):
        pub.indexed([{"k":1},{"k":1}],"k")


def test_digest_before_reporting(tmp_path,pub):
    h=lambda b:hashlib.sha256(b).hexdigest()
    data=b"mode,n\nV,4\n"
    contents=gzip.compress(data,mtime=0)
    blob=tmp_path/"rates.csv.gz"
    blob.write_bytes(contents)
    meta={"sealed":False,"files":{blob.name:{"original_sha256":h(data),"sha256":h(contents)}}}
    path=tmp_path/"packet.json"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="unsealed"):
        pub.Packet(tmp_path)
    archive=pub.Packet.__new__(pub.Packet)
    archive.files=meta['files']
    archive.path=tmp_path
    assert archive.rows("rates")==[{"mode":"V","n":"4"}]
    blob.write_bytes(b"edited")
    with pytest.raises(ValueError,match="tampered"):
        pub.Packet(tmp_path,True)
