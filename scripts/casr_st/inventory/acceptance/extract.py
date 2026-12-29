"""Private audit. Read native artifacts and emit a compact set of verified observations."""
from itertools import product

from .. import archive, sealed
from ..identity import ADAPTIVE, CURRENT, NEW, OLD, TASK, digest, require
from .common import (RUN, SCENE, SEEDS, TABLE, model_spec, present, read, suffix, token)
from .fit import fit
from .native import episode
from .protocol import registration


def references(old):
    require(old.is_dir() and old.name == ADAPTIVE, "invalid historical root")
    prior, trials, summary = sealed.build()
    archive.verify(old, prior, trials, summary)
    catalogue = read(old / "control/scenes.json", summary["adaptive_plan"]["scenes.json"])
    models, episodes = [], []
    for m, seed in product(OLD, SEEDS):
        model = fit(old, old, m, seed, None, prior[m, str(seed)])
        models.append(model)
        for i in SCENE:
            episodes.append(episode(old, model, i, None, catalogue, trials[m, str(seed), str(i)]))
    return models, episodes, prior, summary, catalogue


def available_current(root):
    """No discovery of live runs. Explicit input and all Current receipts are required."""
    if root is None:
        return False
    require(root.name == TABLE and root.is_dir(), "wrong Table 3 root")
    return all(present(root / "control/collected" / (token(*k)+".json"))
               for k in product(CURRENT, SEEDS, SCENE))


def verify_scope(run):
    """Detect unplanned copies instead of silently selecting an apparent winner."""
    model_dirs = {f"{m}_s{s}" for m, s in product(NEW, SEEDS)}
    for sub in ("train", "rollout", "media"):
        path = run / sub / TASK
        if not path.exists():
            continue
        require(path.resolve() == path, "linked experiment root")
        for folder in path.iterdir():
            if not folder.is_dir():
                continue
            require(folder.name in model_dirs and not folder.is_symlink(), "unexpected fit or mode")
            if sub != "train":
                for scene in folder.iterdir():
                    if scene.is_dir():
                        require(scene.name in set(map(str, SCENE)) and not scene.is_symlink(),
                                "unexpected episode")
    expected = {token(*k) for k in product(NEW, SEEDS, SCENE)}
    for sub in ("collected", "finals"):
        for path in (run / "control" / sub).glob("*.json"):
            name = path.stem.removesuffix(".migrated") if sub == "collected" else path.stem
            require(name in expected and not path.is_symlink(), "unregistered collection key")


def pending_model(root, mode, seed):
    path = root / "train" / suffix(mode, seed)
    if not present(path / "completed.json"):
        return "fit_in_progress" if present(path / "manifest.json") else "no_training_receipt"
    if not present(path / "model.pt"):
        return "weight_not_local"
    if not present(root / "control" / f"deploy_{TASK}_{mode}_s{seed}.json"):
        return "no_deployment_receipt"
    return None


def pending_episode(root, mode, seed, scene, model):
    path = root / "rollout" / suffix(mode, seed, scene)
    marker = token(mode, seed, scene)+".json"
    if not present(path / "results.json"):
        return "terminal_not_local" if present(path / "completed.json") else "no_native_terminal"
    if not model:
        return "terminal_without_verified_fit"
    if not present(path / "completed.json"):
        return "unsealed_native_result"
    if not present(root / "control/finals" / marker):
        return "missing_final_acknowledgment"
    return None


def collect(run, old, current=None):
    require(run.is_dir() and run.name == RUN, "wrong experiment root")
    verify_scope(run)
    models, episodes, prior, summary, catalogue = references(old)
    gaps = []
    registries = {}
    for modes, root in ((NEW, run), (CURRENT, current)):
        is_current = modes is CURRENT
        if is_current and not available_current(root):
            continue
        if not present(root / "control/frozen.json"):
            require(not is_current and not any((root / d / TASK).exists() for d in ("train", "rollout", "media")),
                    "evidence without a frozen protocol")
            continue
        reg = registration(root, old, summary, is_current)
        p = reg["protocol"]
        registries[root.name] = dict(frozen_sha256=reg["frozen_sha256"], protocol_sha256=digest(p),
                                     training_revision=p["training_revision"],
                                     short_sha256=p.get("banks", {}).get("short"))
        for mode, seed in product(modes, SEEDS):
            parent = model_spec(mode)["parent_mode"]
            model = None
            reason = pending_model(root, mode, seed)
            if not reason:
                try:
                    model = fit(root, old, mode, seed, reg, prior[parent, str(seed)])
                except FileNotFoundError:
                    reason = "incomplete_fit_transfer"
                except (KeyError, ValueError, TypeError, AssertionError) as exc:
                    raise ValueError(f"{mode} seed {seed} fit failed: {exc}") from exc
            if model is not None:
                models.append(model)
            else:
                require(not is_current, "unverified Current fit")
                gaps.append(dict(mode=mode, seed=seed, scene=None, reason=reason))
            for scene in SCENE:
                reason = pending_episode(root, mode, seed, scene, model)
                if not reason:
                    try:
                        ep = episode(root, model, scene, reg, catalogue)
                        require(not is_current or ep["archive_status"] != "pending", "incomplete Current")
                        episodes.append(ep)
                    except FileNotFoundError:
                        reason = "incomplete_terminal_transfer"
                    except (KeyError, ValueError, TypeError, AssertionError) as exc:
                        raise ValueError(f"{mode} seed {seed} scene {scene}: {exc}") from exc
                if reason:
                    require(not is_current, "unverified Current episode")
                    gaps.append(dict(mode=mode, seed=seed, scene=scene, reason=reason))
        if not is_current:
            from .endpoints import GRID, evidence
            endpoints = {(r["mode"], r["seed"]): r for r in models if r["mode"] in NEW}
            if endpoints.keys() == set(GRID):
                evidence(run, reg, endpoints)
    return dict(schema=1, run_id=run.name, registries=registries,
                models=models, episodes=episodes, gaps=gaps)
