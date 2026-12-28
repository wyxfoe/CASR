"""A duplicate reset is an issue to flag. It never authorizes a replacement scene."""
from importlib import import_module
from pathlib import Path
import json
import pytest


def geometry(tmp_path, monkeypatch, drift):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    source=import_module("adaptive_evidence")
    keys=["smooth","horizontal","cross","bowl"]
    catalog=dict(object_order=keys,duplicate_linf_m=1e-4,scenes=[])
    rows=[]
    for i,(s,x,trial_shift) in enumerate(((9000,.1,0.),(9100,.1001,-.00001),(9101,.2,0.))):
        poses={k:{"position":[x, .01*j, .3]} for j,k in enumerate(keys)}
        catalog["scenes"].append(dict(scene=s,poses=poses,group="T1" if i==0 else "T2",
                                      permutation="120",target_slot=2))
        for j in range(2):
            name=f"T_{i*2+j:03d}"
            folder=tmp_path/name
            folder.mkdir()
            actual=[[x+trial_shift+drift*j,.01*k] for k in range(4)]
            (folder/"reset.json").write_text(json.dumps(dict(reset=dict(objects=actual[:3],destination=actual[3]))))
            (folder/"completed.json").write_text(json.dumps(dict(geometry=dict(reset_xy_m=actual,matches=True))))
            rows.append(dict(native=name,task=source.TM,scene=s,key=name))
    return source.measured_geometry(tmp_path,rows,catalog)


def test_measured_first_assigned_geometry_and_duplication(tmp_path,monkeypatch):
    out=geometry(tmp_path,monkeypatch,.000005)
    assert [d["scene"] for d in out]==[9000,9100,9101]
    assert out[1]["first_key"]=="T_002" and out[1]["n"]==2
    assert out[1]["earlier_within_point1_mm"]=="9000"
    assert out[1]["max_within_scene_mm"]==pytest.approx(.005)
    assert out[1]["nearest_linf_mm"]==pytest.approx(.09)
    assert out[2]["earlier_within_point1_mm"]==""


def test_disagreement_is_not_silently_accepted(tmp_path,monkeypatch):
    with pytest.raises(ValueError, match="differs from plan"):
        geometry(tmp_path,monkeypatch,.001)
