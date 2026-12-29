"""Table 3 equations on named tensors. No model imports, hooks or SDPA."""
import torch
from torch.nn import functional as F


PARENTS = {"V_CUR": "V", "NF_CUR": "NF", "NF_SHARED": "NF", "NF_POST": "NF"}
ROWS = ("V_CUR", "V", "NF_CUR", "NF_SHARED", "NF_POST", "NF")
CURRENT = ("V_CUR", "NF_CUR")
VISION = ("V_CUR", "V")


def channels(row):
    keys = {"current", "length"}
    if row not in CURRENT:
        keys.add("past")
    if row not in VISION:
        keys.add("touch")
    return keys


def linear(weights, name, x):
    return F.linear(x, weights[name + ".weight"], weights[name + ".bias"])


def memories(weights, present, second):
    """Project each camera separately. Only the first read averages the two slots."""
    now, history = [], []
    for camera in range(2):
        address = weights["cam_emb"][camera] + weights["pos_emb"]
        offset = camera * 32
        a, b = present[:, offset:offset + 32].float().chunk(2, dim=1)
        now.append(linear(weights, "proj", (a + b) / 2) + address + weights["time_emb"][2])
        for slot in range(2):
            start = offset + 16 * slot
            clip = second[:, start:start + 16].float()
            history.append(linear(weights, "proj", clip) + address + weights["time_emb"][slot])
    return torch.cat(now, dim=1), torch.cat(history, dim=1)


def readout(weights, row, h, m0, past, valid, touch):
    """Independent differentiable oracle for the delta and the internal readouts."""
    def norm(name, x):
        return F.layer_norm(x, (512,), weights[name + ".weight"], weights[name + ".bias"])

    def attention(name, query, memory):
        def heads(key, x):
            return linear(weights, name + "." + key, x).reshape(len(h), -1, 8, 64)

        q, k, v = heads("q", query), heads("k", memory), heads("v", memory)
        scores = torch.einsum("bihd,bjhd->bhij", q, k) / 8
        return torch.einsum("bhij,bjhd->bihd", scores.softmax(-1), v).flatten(2)

    hn = norm("norm_h", h)
    c = attention("attn_cur", hn, norm("norm_m", m0))
    x = norm("norm_x", h + c)
    gate_inputs = [hn, m0.mean(1, keepdim=True).expand_as(h)]

    def gate(name, inputs):
        hidden = linear(weights, name + ".mlp.0", torch.cat(inputs, dim=-1))
        return linear(weights, name + ".mlp.2", F.silu(hidden)).sigmoid()

    gh = gate("gate_h", gate_inputs)
    result = dict(c=c, x=x, gh=gh)
    query, d = x, None
    if row not in VISION:
        left, right = touch.chunk(2, dim=1)
        summary = torch.cat((left.mean(1), right.mean(1)), dim=-1)[:, None]
        gq = gate("gate_q", [*gate_inputs, summary.expand(-1, 16, -1)])
        selector = x.mean(1, keepdim=True) if row == "NF_SHARED" else x
        u = attention("attn_q", selector, norm("norm_z", touch)).expand_as(h)
        d = gq * u
        result.update(u=u, gq=gq, z_summary=summary)
        if row != "NF_POST":
            query = x + d

    q = norm("norm_q", query)
    mask = valid[:, None, None]
    safe = torch.where(mask, past, 0.)
    r = attention("attn_hist", q, norm("norm_m", safe))
    history = r + d if row == "NF_POST" else r
    y = torch.where(mask, c + gh * history, c)
    hidden = F.gelu(linear(weights, "ff.0", norm("norm_out", y)))
    delta = linear(weights, "out", y + linear(weights, "ff.2", hidden))
    return dict(result, q=q, r=r, y=y, delta=delta)
