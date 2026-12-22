"""Offline gap of the actual TacMind insertion colliders, in the two recorded rigid-body frames.

Reports mesh intersections and Euclidean separation at measured boundaries. Physics can
produce contact inside the contact offset without a mesh crossing. These are geometric
proxies, never substitutes for solver contact impulses or the evaluator.
"""
from pathlib import Path
import argparse
import json
import subprocess
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from casr_movie import read,write,sha,require

EXTRACT = """
from pathlib import Path
import sys,json
from pxr import Usd,UsdGeom,UsdPhysics
import numpy as np
root = Path(sys.argv[1])
parts = []
for asset in ("power_plug","power_socket"):
    stage = Usd.Stage.Open(str(root/asset/"asset.usda"))
    items = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetAttribute('physics:collisionEnabled').Get()]
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    p, = items
    body, = bodies
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())
    mat = np.asarray(xf.GetLocalToWorldTransform(p)*xf.GetLocalToWorldTransform(body).GetInverse())
    mesh = UsdGeom.Mesh(p)
    pts = np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get())==3)
    coords = pts@mat[:3,:3]+mat[3,:3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    parts.append(dict(name=asset,body=str(body.GetPath()),path=str(p.GetPath()),xyz=coords.tolist(),
                      faces=faces.tolist(),offset=p.GetAttribute("physxCollision:contactOffset").Get()))
print(json.dumps(parts))
"""


@njit
def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


@njit
def cross(a,b):
    return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])


@njit
def point_side(p,a,b):
    d = b-a
    t = min(1.,max(0.,dot(d,p-a)/max(1e-32,dot(d,d))))
    v = p-a-t*d
    return dot(v,v)


@njit
def point_triangle(p,a,b,c):
    # Closest point lies either in the face interior or on a boundary edge.
    n = cross(b-a,c-a)
    n2 = dot(n,n)
    if n2>1e-32 and dot(cross(b-a,p-a),n)>=0 and dot(cross(c-b,p-b),n)>=0 and dot(cross(a-c,p-c),n)>=0:
        return dot(n,p-a)**2/n2
    return min(point_side(p,a,b),point_side(p,b,c),point_side(p,c,a))


@njit
def pierces(p,q,a,b,c):
    ab,ac,d = b-a,c-a,q-p
    u = cross(d,ac)
    det = dot(ab,u)
    if abs(det)<1e-24:
        return False
    r = p-a
    x = dot(r,u)/det
    if x<0 or x>1:
        return False
    s = cross(r,ab)
    y = dot(d,s)/det
    return y>=0 and x+y<=1 and 0<=dot(ac,s)/det<=1


@njit
def triangle_d2(a,b,limit):
    best = limit
    for i in range(3):
        j = (i+1)%3
        if pierces(a[i],a[j],b[0],b[1],b[2]) or pierces(b[i],b[j],a[0],a[1],a[2]):
            return 0.
        best = min(best,point_triangle(a[i],b[0],b[1],b[2]),point_triangle(b[i],a[0],a[1],a[2]))
        # The other edge minima, with at least one endpoint, are covered above.
        u = a[j]-a[i]
        for h in range(3):
            v = b[(h+1)%3]-b[h]
            w = a[i]-b[h]
            aa,bb,cc,dd,ee = dot(u,u),dot(u,v),dot(v,v),dot(u,w),dot(v,w)
            det = aa*cc-bb*bb
            if det>1e-28:
                s,t = (bb*ee-cc*dd)/det,(aa*ee-bb*dd)/det
                if 0<s<1 and 0<t<1:
                    q = w+s*u-t*v
                    best = min(best,dot(q,q))
    return best


@njit
def aabb_distance2(a0,a1,b0,b1):
    d = 0.
    for k in range(3):
        u = max(0.,a0[k]-b1[k],b0[k]-a1[k])
        d += u*u
    return d


@njit
def nearest(a,lo,hi,b,bl,bh,bmin,bmax,upper):
    best = upper
    for i in range(len(a)):
        if aabb_distance2(lo[i],hi[i],bmin,bmax)>=best:
            continue
        for j in range(len(b)):
            if aabb_distance2(lo[i],hi[i],bl[j],bh[j])<best:
                best = triangle_d2(a[i],b[j],best)
                if best<=1.e-22:
                    return 0.
    return best


class Pair:
    def __init__(self,parts):
        a,b = parts
        self.a = np.asarray(a["xyz"])
        self.ai = np.asarray(a["faces"])
        xyz = np.asarray(b["xyz"])
        self.tree = cKDTree(self.a)
        self.b = xyz[np.asarray(b["faces"])]
        self.bxyz = xyz
        self.bounds = (self.b.min(1),self.b.max(1),xyz.min(0),xyz.max(0))
        self.meta = [{k:v for k,v in item.items() if k not in ("xyz","faces")} for item in parts]

    def gaps(self,plug,socket):
        local = Rotation.from_quat(socket[:,[4,5,6,3]]).inv()
        orientation = local*Rotation.from_quat(plug[:,[4,5,6,3]])
        shift = local.apply(plug[:,:3]-socket[:,:3])
        gaps = []
        for mat,v in zip(orientation.as_matrix(),shift):
            r = self.tree.query((self.bxyz-v)@mat)[0].min()
            tri = (self.a@mat.T+v)[self.ai]
            d2 = nearest(tri,tri.min(1),tri.max(1),self.b,*self.bounds,r*r+1e-16)
            gaps.append(np.sqrt(d2)*1000.)
        return np.asarray(gaps)


def meshes(base,python):
    raw = subprocess.check_output([str(python),"-B","-c",EXTRACT,str(base.resolve())],text=True)
    return Pair(json.loads(raw))


def inspect(pair,folder,base,out):
    m = read(folder/"metrics.json")
    src = read(Path(m["source"])/"trace.json")
    task = src["contract"]["task_definition"]
    if m["task"]=="precision/04":
        require(all(x["scale"]==[1,1,1] for x in task["objects"].values()),"unexpected static scale")
    else:
        c = task["episode_config"]
        require(c["payload_scale"]==c["fixture_scale"]==1.,"unexpected dynamic scale")
    destination = out/folder.parent.parent.name/folder.parent.name/folder.name
    file = destination/"mesh.npz"
    stamp = file.with_suffix(".json")
    require(sha(folder/"trajectory.npz")==m["trajectory_sha256"],"changed movement")
    if stamp.is_file():
        existing = read(stamp)
        require(sha(file)==existing["sha256"] and existing["trajectory"]==m["trajectory_sha256"],"stale gap")
        return existing
    with np.load(folder/"trajectory.npz") as z:
        gap = pair.gaps(z["plug_pose"],z["socket_pose"])
        time = z["time"]
    destination.mkdir(exist_ok=True,parents=True)
    with file.open("xb") as f:
        np.savez(f,time=time,gap_mm=gap)
    first = lambda d: float(time[gap<=d][0]) if np.any(gap<=d) else None
    evidence = dict(task=m["task"],policy=m["mode"],seed=m["scene_seed"],trajectory=m["trajectory_sha256"],
              source=str(folder),sha256=sha(file),first_intersection_s=first(1e-6),min_gap_mm=float(gap.min()),
              min_at_s=float(time[gap.argmin()]),within_0_2_mm_s=first(.2),within_0_8_mm_s=first(.8),
              observable="unsigned collision mesh separation sampled at 20 Hz, no inference of force",
              parts=pair.meta,files={str(p.relative_to(base)):sha(p) for p in
                     [base/"power_socket/collision.usda",base/"power_plug/collision.usdc",
                      base/"power_socket/asset.usda",base/"power_plug/asset.usda"]})
    write(stamp,evidence)
    print(folder.name,m["task"],m["scene_seed"],"min mm",evidence["min_gap_mm"],"intersection s",
          first(1e-6),"near s",first(.2),first(.8),flush=True)
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets",type=Path,default=Path("runs/bench_dev_20261221/TacMind/assets/objects"))
    parser.add_argument("--python",type=Path,default=Path("runs/openvitac_20261215/OpenViTac/.venv/bin/python"))
    parser.add_argument("--root",type=Path,default=Path("runs/isaac_visual_diagnosis"))
    parser.add_argument("--out",type=Path,default=Path("runs/isaac_visual_diagnosis/mesh_separation"))
    a = parser.parse_args()
    pair = meshes(a.assets,a.python)
    for task in ("precision_04","dynamic_00"):
        for p in sorted((a.root/task).glob("seed_*/[!.]*/metrics.json")):
            inspect(pair,p.parent,a.assets,a.out)


if __name__=="__main__":
    main()
