"""Passive TacMind recorder for the unmodified GSmini expert and official evaluator.

A state row and RGB sample describe one control boundary. Action row i covers
[state i, state i+1]. Never read an automatic-reset state as a final state.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np

from tacmind_rollout import CAMERAS, PADS, PREFIX, RECOG, checksum, require


def array(x):
    return x.detach().cpu().numpy().copy()


def dump(path, value):
    def cast(x):
        if isinstance(x, np.generic):
            return x.item()
        if hasattr(x, "tolist"):
            return x.tolist()
        raise TypeError(type(x))
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False, default=cast)


def body(env, key):
    b = env.scene[key].data
    return np.r_[array(b.root_pos_w[0]), array(b.root_quat_w[0]), array(b.root_vel_w[0])]


def position(env, names, target):
    robot = env.scene["robot"].data
    ee = env.scene["ee_frame"].data
    return dict(joints=array(robot.joint_pos[0]), velocity=array(robot.joint_vel[0]),
                robot_base=body(env,"robot"), ee=np.r_[array(ee.target_pos_w[0,0]),array(ee.target_quat_w[0,0])],
                objects=np.stack([body(env,n) for n in names]), destination=body(env,target))


class ObserverCamera:
    """Standalone render product outside env.scene. No physics, lighting, viewport or policy changes."""
    def __init__(self, env, center, task):
        import omni.replicator.core as rep
        from pxr import UsdGeom, Gf
        path = "/World/CASR_Observer"
        camera = UsdGeom.Camera.Define(env.sim.stage,path)
        width, height = 960, 720
        focus = np.round(center, 3)
        focus[2] += .069
        offset = np.array([.39,-.49,.285])
        if task in RECOG:
            offset *= 1.24
        if task == "dynamic/00":
            offset *= 1.17
        eye = focus + offset
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, focus)),
                                          Gf.Vec3d(0,0,1)).GetInverse()
        camera.AddTransformOp().Set(matrix)
        camera.GetFocalLengthAttr().Set(24.)
        camera.GetHorizontalApertureAttr().Set(19.2)
        camera.GetVerticalApertureAttr().Set(14.4)
        camera.GetClippingRangeAttr().Set(Gf.Vec2f(.025,5.))
        self.info = dict(path=path,eye=eye,look_at=focus,up=[0,0,1],size=[width,height],
                         focal_length=24.,horizontal_aperture=19.2,role="observer only")
        self.product = rep.create.render_product(path,(width,height))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb",device="cpu")
        self.rgb.attach([self.product])

    def read(self):
        x = np.asarray(self.rgb.get_data())
        if x.ndim==3 and x.shape[:2]==(720,960) and x.dtype==np.uint8:
            return np.ascontiguousarray(x[...,:3])
        return None

    def close(self):
        self.rgb.detach([self.product.path])
        self.product.destroy()


class ContactLog:
    """PhysX contact notifications only. No edits to offsets, body/solver flags or thresholds for physics."""
    def __init__(self,env,target):
        from pxr import PhysxSchema, PhysicsSchemaTools
        from omni.physx import get_physx_simulation_interface
        obj,fixture = (env.scene[k].root_physx_view.prim_paths[0] for k in ("object",target))
        self.paths = (obj,fixture)
        self.actors = set(self.paths)
        self.count = 0
        self.errors = []
        self.pending = []
        self.sub = None
        # Only enable report generation. Do not use activate_contact_sensors, which also
        # changes sleep thresholds in some Isaac Lab releases.
        prim = env.sim.stage.GetPrimAtPath(obj)
        self.original = prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
        if not self.original:
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        self.path = lru_cache(maxsize=256)(lambda i:str(PhysicsSchemaTools.intToSdfPath(i)))
        self.sub = get_physx_simulation_interface().subscribe_contact_report_events(self.receive)

    def receive(self,headers,data):
        try:
            for h in headers:
                a,b = self.path(h.actor0),self.path(h.actor1)
                if self.paths[0] not in (a,b):
                    continue
                self.count += 1
                if {a,b} != self.actors or not h.num_contact_data:
                    continue
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    c = data[i]
                    self.pending.append((float(c.separation),float(np.linalg.norm(c.impulse))))
        except Exception as e:
            if not self.errors:
                self.errors.append(str(e))

    def sample(self):
        points,self.pending = self.pending,[]
        return dict(pair_points=len(points), pair_impulse_Ns=sum(p[1] for p in points),
                    pair_min_separation_m=min((p[0] for p in points),default=np.nan))

    def close(self):
        self.sub = None
        self.path.cache_clear()


def images(env, last=False):
    from benchmark.contracts import camera_image
    for key in (*CAMERAS,*PADS):
        if last:
            # _reset_idx runs before obs_buf is filled. Query the existing sensor output.
            field = "rgb" if key in CAMERAS else "tactile_rgb"
            raw = env.scene[key].data.output[field][0,...,:3]
        else:
            raw = camera_image(env,key)
        yield key, array(raw)


def save_frame(store, key, i, pixels):
    from PIL import Image
    require(pixels.dtype==np.uint8 and pixels.ndim==3 and pixels.shape[-1]==3,
            f"{key} {pixels.shape} {pixels.dtype}")
    buf = BytesIO()
    if key in PADS:
        Image.fromarray(pixels).save(buf,format="PNG",compress_level=1)
        ext = "png"
    else:
        Image.fromarray(pixels).save(buf,format="JPEG",quality=98,subsampling=0)
        ext = "jpg"
    store.writestr(f"{key}/{i:05d}.{ext}",buf.getvalue())


class Trace:
    def __init__(self,resources,env,task,suite,mode,seed,base,video,meta):
        from benchmark.catalog import candidate_names
        from benchmark.backends.gsmini.environment import environment_contract
        from benchmark.tasks.success import success_contract
        from benchmark.learning.provenance import matching_recordings
        self.env,self.seed,self.mode = env,seed,mode
        self.task = suite.removeprefix("tac_")+f"/{task['task_id']:02d}"
        self.folder = base/self.task/mode/f"scene_{seed}"
        self.folder.mkdir(exist_ok=False,parents=True)
        self.frames = self.camera = self.contact = None
        self.started = self.finished = self.terminal = False
        self.states,self.commands,self.goals,self.chunks = [],[],[],[]
        self.terms = []
        if self.task in RECOG:
            real_names = list(candidate_names(task))
            self.names = ["object" if n==task["obj_of_interest"][0] else n for n in real_names]
        else:
            self.names = ["object"]
            real_names = [task["obj_of_interest"][0] if task["obj_of_interest"] else "power_plug"]
        self.target = "fixture" if suite=="tac_dynamic" else task["targets"][0]
        cfg = environment_contract(env,task,suite=suite)
        align = matching_recordings(meta["selected_recording_versions"],cfg)
        self.info = dict(task=self.task,mode=mode,scene_seed=seed,train_seed=None if mode=="expert" else 0,
                         dt=env.step_dt,decimation=env.cfg.decimation,physics_dt=env.cfg.sim.dt,
                         contract=cfg,alignment=align,score=success_contract(task,suite=suite),
                         object_names=real_names,scene_keys=self.names,destination=self.target,
                         joint_names=list(env.scene["robot"].joint_names),quaternion="wxyz",units="m rad s N",
                         reset=position(env,self.names,self.target),
                         filters=list(env.scene["gsmini_left_contact"].cfg.filter_prim_paths_expr),
                         simulation_device=str(env.device))
        require(abs(env.step_dt-.05)<1e-9,"not the official 20 Hz control contract")
        require(align["matching_control_and_camera_episodes"]==80, f"controller or cameras changed: {align}")
        resources.callback(self.close)
        if video:
            a = self.info["reset"]
            center = np.vstack([a["objects"][:,:3],a["destination"][:3]]).mean(0)
            if self.task=="dynamic/00":
                center = a["destination"][:3].copy()
                center[1] = a["robot_base"][1]
            self.camera = ObserverCamera(env,center.astype(float),self.task)
            self.info["external_camera"] = self.camera.info
            self.frames = zipfile.ZipFile(self.folder/"rgb.zip","x",allowZip64=True)
        if self.task not in RECOG:
            self.contact = ContactLog(env,self.target)
        print("OBSERVER",self.task,mode,seed,"reset",self.info["reset"]["objects"][:,:3],
              self.info["reset"]["destination"][:3],self.info.get("external_camera"),flush=True)

    def start(self):
        env = self.env
        self.started = True
        self.info["first_counter"] = int(env.common_step_counter)
        self.info["initial"] = position(env,self.names,self.target)
        self.info["arm_limits"] = array(env.action_manager.get_term("arm_action").position_limits[0])
        self.info["platform_mount"] = getattr(env,"settled_platform_mount",None)
        self.info["initial_fixture_velocity_y"] = getattr(env,"fixture_velocity_y",None)
        if self.camera:
            n = 0
            while n<8:
                img = self.camera.read()
                if img is not None and img.max()>10:
                    break
                env.sim.render()
                n += 1
            self.info["render_only_warmup"] = n
            before,after = self.info["initial"],position(env,self.names,self.target)
            for key in before:
                np.testing.assert_array_equal(before[key],after[key])
        dump(self.folder/"reset.json",self.info)
        self.capture()
        reset = env._reset_idx
        def intercept(ids):
            if len(ids) and not self.terminal and self.started:
                self.terminal = True
                self.terms = [k for k,v in zip(env.termination_manager.active_terms,
                             env.termination_manager._term_dones[0].tolist()) if v]
                self.capture(last=True)
            return reset(ids)
        env._reset_idx = intercept

    def capture(self,last=False):
        env = self.env
        i = len(self.states)
        row = position(env,self.names,self.target)
        row["sim_step"] = int(env.common_step_counter)
        require(row["sim_step"]==self.info["first_counter"]+i, "extra or missing control step")
        if self.contact:
            row.update(self.contact.sample())
        for key,suffix in (("gel","contact"),("case","case_contact")):
            sides = [env.scene[f"gsmini_{s}_{suffix}"].data for s in ("left","right")]
            row[key+"_force_w"] = np.stack([array(x.force_matrix_w_history[0]).sum(1)[::-1] for x in sides],axis=1)
            row[key+"_net_w"] = np.stack([array(x.net_forces_w_history[0]).sum(1)[::-1] for x in sides],axis=1)
        row["actual_opening_m"] = row["joints"][7:].sum()
        if self.commands:
            row["arm_processed"] = array(env.action_manager.get_term("arm_action").processed_actions[0])
            row["finger_processed"] = array(env.action_manager.get_term("gripper_action").processed_actions[0])
        self.states.append(row)
        if self.camera:
            image = self.camera.read()
            require(image is not None and image.max()>4,"external RGB unavailable")
            views = dict(images(env,last))
            views["external"] = image
            for key,x in views.items():
                save_frame(self.frames,key,i,x)
            if i==0:
                self.info["shapes"] = {k:list(v.shape) for k,v in views.items()}
                from PIL import Image
                Image.fromarray(image).save(self.folder/"first.png")
        if i%50==0:
            print("BOUNDARY",self.mode,self.seed,i,"xyz",row["objects"][0,:3],
                  "goal root",row["destination"][:3],flush=True)

    def scored(self,goal):
        if not self.terminal:
            self.capture()
        self.goals.append(goal)

    def close(self):
        if self.camera is not None:
            self.frames.close()
        if self.contact is not None:
            self.info["pair_report"] = dict(paths=self.contact.paths,actor_headers=self.contact.count,
                        errors=self.contact.errors,report_already_enabled=self.contact.original)
            self.contact.close()
        if self.started and self.commands and len(self.commands)==len(self.goals)==len(self.states)-1:
            self.export()
        if self.camera is not None:
            self.camera.close()
        self.env = self.contact = self.camera = self.frames = None

    def export(self):
        rows = {k:np.stack([x[k] for x in self.states]) for k in self.states[0]}
        for key in ("arm_processed","finger_processed"):
            rows[key] = np.stack([s[key] for s in self.states[1:]])
        raw,applied,command = np.stack(self.commands).transpose(1,0,2)
        np.testing.assert_allclose(rows["arm_processed"],applied[:,:7],atol=3e-6,rtol=0)
        np.testing.assert_allclose(applied[:,7],np.clip(raw[:,7],-1,1),atol=1e-6)
        rows.update(raw_targets=raw,applied_targets=applied,controller_command=command,
                    success=np.asarray([bool(x["success"]) for x in self.goals]),
                    time=np.arange(len(self.states),dtype="d")*.05)
        if self.mode!="expert":
            chunks = np.stack(self.chunks)
            returned = PREFIX if self.mode in ("act","diffusion") else 16
            require(chunks.shape==((len(raw)+PREFIX-1)//PREFIX,returned,8),"missed action chunks")
            np.testing.assert_array_equal(chunks[:,:PREFIX].reshape(-1,8)[:len(raw)],raw)
            rows.update(predicted_chunks=chunks)
        path = self.folder/"trajectory.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream,**rows)
        dump(self.folder/"goals.json",self.goals)
        self.info.update(steps=len(raw),terms=self.terms,pre_reset=self.terminal,goal=self.goals[-1],
                         files={p.name:checksum(p) for p in self.folder.iterdir() if p.is_file()})
        dump(self.folder/"trace.json",self.info)
        print("TRACE",self.task,self.mode,self.seed,len(raw),self.terms,self.goals[-1],flush=True)

@contextmanager
def watch(out,meta,mode,video_seeds,runner=None):
    """Wrap the official API at its existing reset, scoring and action boundaries."""
    from benchmark.backends.gsmini import environment, recording
    from benchmark.expert import tabletop
    from benchmark.learning import evaluation_env as ee
    from benchmark.tasks.recog import gsmini as recog
    from benchmark.tasks.success import TaskSuccessMonitor
    import tacmind_rollout
    suite = meta["suite"]
    original = environment.initialize_task_environment
    current = None

    def init(resources,env,seed,*,task):
        nonlocal current
        original(resources,env,seed,task=task)
        current = Trace(resources,env,task,suite,mode,seed,out,seed in video_seeds,meta)

    def hook_expert(resources,env,*args,task,**kw):
        record(resources,env,*args,task=task,**kw)
        observer = current
        observer.start()
        monitor = TaskSuccessMonitor(env,task,suite=suite)
        step = env.step
        term = env.action_manager.get_term("arm_action")

        def instrument(action):
            raw = action[0].detach().clone()
            decoded = array(raw)
            decoded[:7] = array((raw[None,:7]*term._scale+term._offset)[0])
            applied = decoded.copy()
            applied[7] = np.clip(applied[7],-1,1)
            observer.commands.append(np.stack([decoded,applied,array(raw)]))
            result = step(action)
            observer.scored(monitor.update())
            return result
        env.step = instrument

    start = ee.PolicyEvaluationSession.start_monitor
    def start_tap(session,env,limit):
        result = start(session,env,limit)
        current.start()
        return result
    set_action = ee.set_policy_action
    def set_tap(target,action,arm):
        applied = set_action(target,action,arm)
        current.commands.append(np.stack([array(target[0]),array(applied[0]),array(action[0])]))
        return applied
    after = ee.policy_goal_after_step
    def after_tap(env,monitor,*,extra_environment):
        goal = after(env,monitor,extra_environment=extra_environment)
        current.scored(goal)
        return goal
    with ExitStack() as stack:
        for module in (environment,tabletop,recog):
            if hasattr(module,"initialize_task_environment"):
                stack.enter_context(patch.object(module,"initialize_task_environment",init))
        if mode=="expert":
            record = recording._start_episode
            for module in (recording,tabletop,recog):
                stack.enter_context(patch.object(module,"_start_episode",hook_expert))
        else:
            stack.enter_context(patch.object(ee.PolicyEvaluationSession,"start_monitor",start_tap))
            stack.enter_context(patch.object(ee,"set_policy_action",set_tap))
            stack.enter_context(patch.object(ee,"policy_goal_after_step",after_tap))
            # Keep the original runner and the exact input/output packet intact.
            namespace = runner.select_action.__func__.__globals__
            receive = namespace["receive"]
            def reply(channel):
                packet = receive(channel)
                if "target" in packet:
                    current.chunks.append(packet["target"].copy())
                return packet
            stack.callback(namespace.__setitem__,"receive",receive)
            namespace["receive"] = reply
        yield


def expert(app,root,out,task,meta,seed):
    """Use the upstream online expert, including the native recorder and its own checks."""
    from benchmark.tasks.precision import gsmini as precision
    from benchmark.tasks.dynamic import gsmini as dynamic
    from benchmark.tasks.recog import gsmini as recog
    from benchmark.expert import tabletop
    from benchmark.tasks.dynamic import episode
    from benchmark import catalog
    from benchmark.learning.evaluation_env import PolicyEvaluationSession
    from benchmark.tasks.success import success_contract
    from benchmark.backends.gsmini import environment
    contract = meta["recording_contract"]
    nominal = PolicyEvaluationSession.from_recording(app,contract)
    auth = catalog.get_task(nominal.suite,nominal.task["task_id"])
    require(json.loads(json.dumps(auth))==json.loads(json.dumps(nominal.task)),"expert and evaluation tasks differ")
    native = {"precision":precision,"dynamic":dynamic,"recog":recog}[task.split("/")[0]]
    get_cfg = tabletop.make_tabletop_environment_config
    get_dynamic = episode.make_dynamic_environment_config
    default = environment._make_env_cfg
    # Use the identical recorded camera and actuator calibration for both participants.
    def table_cfg(*args,**kw):
        return get_cfg(*args,**{**kw,"recorded_contract":contract})
    def dyn_cfg(*args,**kw):
        return get_dynamic(*args,**{**kw,"recorded_contract":contract})
    def cap_cfg(*args,**kw):
        return default(*args,**{**kw,"recorded_contract":contract})
    with watch(out,meta,"expert",[seed]), patch.object(tabletop,"make_tabletop_environment_config",table_cfg), \
            patch.object(episode,"make_dynamic_environment_config",dyn_cfg), patch.object(recog,"_make_env_cfg",cap_cfg):
        native.run(app,seed,out/"expert.hdf5",nominal.task["task_id"])
    folder = out/task/"expert"/f"scene_{seed}"
    result = json.loads((folder/"trace.json").read_text())
    require(json.loads(json.dumps(success_contract(nominal.task,suite=nominal.suite)))==result["score"],
            "changed scoring")
    return dict(task=task,mode="expert",steps=result["steps"],successes=int(result["goal"]["success"]),
                source="official online expert",seed=seed,trace=checksum(folder/"trace.json"))
