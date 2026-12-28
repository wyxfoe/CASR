"""Count named tensors without constructing the policy or opening checkpoint files."""
from __future__ import annotations

import hashlib

from .core import SECONDARY, TM, check, matches


def tensor_sizes(task, mode):
    counts = {"memory.cam_emb": 2*512, "memory.time_emb": 3*512, "memory.pos_emb": 16*512}

    def affine(name, inputs, outputs):
        counts[name+".weight"] = inputs*outputs
        counts[name+".bias"] = outputs

    affine("memory.proj", 1024, 512)
    affine("net.input_proj", 8, 512)
    affine("net.cond_embed", 9 if task == TM else 8, 512)
    affine("net.time_embed.1", 256, 1024)
    affine("net.time_embed.3", 1024, 512)
    affine("net.out_proj", 512, 8)
    affine("net.norm", 1, 512)
    for i in range(4):
        prefix = f"net.transformer_blocks.{i}."
        affine(prefix+"ada_ln.1", 512, 6*512)
        affine(prefix+"attn.qkv", 512, 3*512)
        affine(prefix+"attn.proj", 512, 512)
        for k in ("q_norm", "k_norm"):
            affine(prefix+"attn."+k, 1, 64)
        affine(prefix+"mlp.fc1", 512, 2048)
        affine(prefix+"mlp.fc2", 2048, 512)

    def attention(name):
        for key in "qkv":
            affine("casr.attn_"+name+"."+key, 512, 512)

    def gate(name):
        path = "casr.gate_"+name
        if mode in ("SS", "IS"):
            counts[path+".logit"] = 1
        else:
            affine(path+".mlp.0", 1024 if name == "h" else 2048, 64)
            affine(path+".mlp.2", 64, 1)

    for k in ("h", "x", "m", "q", "out"):
        affine("casr.norm_"+k, 1, 512)
    attention("cur")
    attention("hist")
    affine("casr.ff.0", 512, 1024)
    affine("casr.ff.2", 1024, 512)
    affine("casr.out", 512, 512)
    gate("h")
    if mode != "V":
        affine("casr.norm_z", 1, 512)
    if mode not in ("V", "NF"):
        attention("f")
        affine("casr.instant", 128, 512)
        gate("f")
    if mode not in ("V", "D"):
        if mode not in ("SS", "SD"):
            attention("q")
        gate("q")
    return counts


def check_capacity(info, done):
    sizes = tensor_sizes(info["task"], info["mode"])
    total = sum(sizes.values())
    check(sizes.keys() == info["init_tensors"].keys(), "inconsistent model tensor names")
    for name, size in sizes.items():
        if name.startswith("casr.out.") or (name.startswith("casr.gate_") and
                                           (".mlp.2." in name or name.endswith(".logit"))):
            expected = hashlib.sha256(bytes(size*4)).hexdigest()
            check(expected == info["init_tensors"][name], "nonzero initial "+name)
    matches(done, dict(states=len(sizes), params=total, trainable=total), "policy size")
    for k, record in done["activity"].items():
        missing = set(record["no_signal"])
        check(missing <= sizes.keys() and len(missing) == len(record["no_signal"]), "gradient names")
        matches(record, dict(n_active=total-sum(sizes[n] for n in missing), connected=total),
                "active parameter count at "+k)
    return {group+"_params": sum(n for name, n in sizes.items() if name.startswith(group+"."))
            for group in ("casr", "memory", "net")}


def capacity_deltas(models):
    out = []
    for task, seed in sorted({(t, s) for t, m, s in models}):
        for contrast in ("Full-DPX", *SECONDARY):
            arms = contrast.replace("(", "").replace(")", "").split("-")
            if not all((task, a, seed) in models for a in arms):
                continue
            result = {}
            for field in ("params", "trainable", "n_active_8000", "casr_params"):
                result[field+"_delta"] = sum(coef*models[task, arm, seed][field]
                                              for arm, coef in zip(arms, (1, -1, -1, 1)))
            out.append(dict(task=task, seed=seed, contrast=contrast, **result))
    return out
