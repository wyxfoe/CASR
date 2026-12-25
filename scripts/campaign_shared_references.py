"""Export only historical recordings to the same 60 Hz four-view format as the new jobs."""
import argparse
from pathlib import Path
import shutil

from casr_movie import read, require, sha, write, verify
from report_univtac import validate
from uni_eval_video import render
from campaign_shared import SCENES


def export(original,out,reuse=None):
    dest=out/"videos"
    dest.mkdir(exist_ok=False,parents=True)
    result={}
    for group in ("fm_single01","fm_native01","control02"):
        folder=original/"output"/group
        plan,proof=read(folder/"plan.json"),read(folder/"complete.json")
        schema="S1" if group=="fm_single01" else "S0"
        modes=("vision","parallel","query","hybrid") if group=="control02" else ("vision",)
        for mode in modes:
            job=dict(job_id=group,mode=mode,schema=schema,
                     variant="physical_zero" if schema=="S1" else "native")
            for seed in (8801,8800,8802,8803,8804):
                row,dist=validate(folder,plan,proof,mode,seed)
                source=folder/f"{seed}_{mode}"
                name=f"{group}_{seed}_{mode}.mp4"
                file=dest/name
                if reuse is not None and (reuse/name).is_file():
                    prior=read((reuse/name).with_suffix(".json"))
                    require(prior["job"]==job and prior["scene"]==seed and
                            prior["result"]==row["result_sha256"] and prior["path"]=="videos/"+name and
                            prior["source"]==sha(source/"rgb.zip") and
                            verify(reuse/name,row["steps"]+1,60,100)==prior["video"],"stale reference preview")
                    shutil.copyfile(reuse/name,file)
                    write(file.with_suffix(".json"),prior)
                    result[name]=prior
                else:
                    result[name]=render(job,source,dest,row,dist)
                require(result[name]["video"]["sha256"]==sha(file),"copy failed")
                print(name,result[name]["video"]["decoded"],flush=True)
    require(len(result)==30,"incomplete reference videos")
    write(out/"manifest.json",dict(script=sha(__file__),videos=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reuse",type=Path)
    export(**vars(p.parse_args()))
