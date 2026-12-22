from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
pytest.importorskip("numba")
from tacmind_mesh import triangle_d2, Pair


def test_mesh_gap_includes_piercing_and_interior_edge_pairs():
    a = np.array([[-1.,0,0],[1.,0,0],[0,-1.,0]])
    b = np.array([[0.,-1.,.5],[0,1.,.5],[0.,0.,1.]])
    assert triangle_d2(a,b,np.inf)==pytest.approx(.25)
    assert triangle_d2(a,b-[0,0,.75],np.inf)==0.
    assert triangle_d2(a,a+[0,0,2],np.inf)==pytest.approx(4.)
    assert triangle_d2(a,a,np.inf)==0.


def test_mesh_gap_in_rotating_socket_frame():
    a = {"xyz":[[0.,0,0],[.002,0,0],[0,.002,0]],"faces":[[0,1,2]]}
    q = np.sqrt(.5)
    pose = np.array([[0.,0,0,1,0,0,0],[.5,0,1,q,q,0,0]])
    plug = pose.copy()
    plug[0,2] += .002
    plug[1,1] -= .002
    np.testing.assert_allclose(Pair([a,a]).gaps(plug,pose),[2,2],atol=1e-6)
