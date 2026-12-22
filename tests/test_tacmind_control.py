from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from analyze_tacmind_control import classify_contact,recog


def test_contact_load_and_filter_mapping():
    assert classify_contact([0,1,1,1,1,0])==[]
    assert classify_contact([0]+[1]*5+[0]+[1]*5)==[[2,12]]
    n = 30
    z = dict(raw_targets=np.zeros((n,8)),objects=np.zeros((n+1,2,13)),ee=np.zeros((n+1,7)),
        gel_force_w=np.zeros((n+1,5,2,2,3)),case_force_w=np.zeros((n+1,5,2,2,3)),
        success=np.zeros(n),destination=np.zeros((n+1,13)))
    z["gel_force_w"][2:6,:,0,0,0] = .2
    z["gel_force_w"][10:25,:,:,1,0] = .1
    z["objects"][14:20,1,2] = .025
    names = ["cap_smooth","cap_horizontal"]
    meta = dict(task="recog/03",object_names=names,filters=["/scene/"+k for k in names],
                scene_keys=["cap_smooth","object"],score=dict(goals=[dict(ref_obj="cap_horizontal")]))
    result,_ = recog(z,meta,[dict(success=False)]*n)
    assert result["first_touched"]=="cap_smooth" and result["correct_choice"] and result["grasp"]
    assert result["different_cap_after_contact"] and result["contact_events"]==2
    assert not result["stable_correct_placement"] and result["first_selection_s"]==.7
    assert result["first_contact_s"]==.06 and result["contact_to_selection_s"]==.64
