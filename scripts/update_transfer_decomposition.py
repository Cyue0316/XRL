"""EXP-006 D2: difficulty-conditioned update transfer decomposition (S/K/I).

Protocol: docs/experiments/math/2026-09-22-update-transfer-decomposition.md

Per (arm, trainer step tau) and per optimizer substep (2 per trainer step;
row -> substep via (row % 64) // 32):

  S_tau(x)  closed-form logit-space learning signal ||G_tau(x)||_2. Token
            coefficient (clip-interior, asserted) c_t = -A_t r_t + beta_kl (1 -
            exp(ref_t - l_t)); ||G_t||^2 = c_t^2 (1 - 2 pi_t[y] + sum_v pi^2).
            Reported scale-free (per-sample token-mean c_t) and realized
            (micro weight 1/(n_micros*T_micro), sum_x g_x == batch grad).

  K_tau(x)  Gaussian-sketch ||J_u(o) M_tau J_u(U_x)^T||_F per probe o of the
            frozen probe64 bank. M_tau = linear (momentum-free) AdamW
            preconditioner with the *batch* second moment of this substep.
            n_sk sketches: backward J^T z on the group, dual fwd J_u(o) w.

  I_tau(x)  realized per-sample one-step AdamW update (one-sample semantics:
            per-sample m1/v1 from the substep anchor state), probe-bank fp32
            readout of per-position ||Delta log pi|| and target Delta log p.
            I_lin: readout of theta - M_tau g_x (the -T K G direction).

Gates: A twin-vs-actual-checkpoint fidelity (weight + bank function level);
B superposition (sum g_x vs joint backward) <= 1e-4; C clip inactive; D
realized vs linear readouts (pearson); E closed-form G vs native-loss autograd
on the shortest group (bf16 tolerance).

Precision protocol (pre-registered): probe-side (readouts, lse, pi, JVP) fp32;
group-side forward/backward under bf16 autocast + flash kernel = the training
compute path itself (FSDP param_dtype=bf16), grads accumulate fp32. This is
the fp32-twin convention of EXP-006 sections 16/19 applied to the readout side.

Usage:
  python3 scripts/update_transfer_decomposition.py check-deshard --arm frontier_only --step 1
  python3 scripts/update_transfer_decomposition.py selftest-adam
  python3 scripts/update_transfer_decomposition.py run --arm easy_only --step 1 \
      --out-dir ... [--gate-E] [--smoke]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

MNT = "/mnt/amedelastic-et117-aidc/common/binzhou.cy"
D2_CKPT_ROOT = f"{MNT}/ckpt/XRL/math/exp006_d2probe"
D2_SNAP_ROOT = f"{MNT}/ckpt/XRL/EXP-006-math/exp006_d2probe"
# 2026-09-22: the original modelhub mount path went dangling with the machine
# reimage; the identical model (modelhub id 114003 / version 61100149) is
# re-downloaded locally. Override via env; default kept for provenance.
BASE_MODEL = os.environ.get("XRL_BASE_MODEL", f"{MNT}/models/Qwen2.5-Math-1.5B")
PROBE_BANK = os.environ.get(
    "XRL_PROBE_BANK", "/home/admin/analysis/EXP-006/seed42_probe64_v2/data/response_bank.jsonl"
)

PROMPT_COLS = 1024
WORLD = 8
POS_CHUNK = 2048
LR_TOTAL_STEPS = 116
LR_BASE = 3e-6
CLIP = 0.2
DUAL_CLIP_C = 3.0


def snap_path(arm: str, step: int) -> str:
    return f"{D2_SNAP_ROOT}/{arm}/seeds/seed42/analysis_artifacts/update_snapshots/step_{step:06d}.pt"


def actor_path(arm: str, step: int) -> str:
    return f"{D2_CKPT_ROOT}/{arm}/seeds/seed42/checkpoints/global_step_{step}/actor"


def lr_at_trainer_step(step: int) -> float:
    """Scheduler steps once AFTER each trainer step (replay_update_step.py
    mirrors this), so trainer step tau runs at lr(tau-1)."""
    return 0.5 * LR_BASE * (1 + math.cos(math.pi * (step - 1) / LR_TOTAL_STEPS))


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- desharding


def _local(t):
    return t.to_local() if "DTensor" in type(t).__name__ else t


def load_model_state_cpu(actor_dir: str) -> dict[str, torch.Tensor]:
    shards = [
        torch.load(f"{actor_dir}/model_world_size_{WORLD}_rank_{r}.pt", map_location="cpu", weights_only=False)
        for r in range(WORLD)
    ]
    out = {}
    for k in shards[0]:
        out[k] = torch.cat([_local(s[k]) for s in shards], dim=0)
    return out


LAYER_PARAM_SUFFIXES = (
    "self_attn.q_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.weight",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
)


def build_flat_layout(model_state: dict[str, torch.Tensor], n_layers: int):
    units = [[("model.embed_tokens.weight", model_state["model.embed_tokens.weight"].numel()),
              ("model.norm.weight", model_state["model.norm.weight"].numel())]]
    for i in range(n_layers):
        units.append([(f"model.layers.{i}.{s}", model_state[f"model.layers.{i}.{s}"].numel())
                      for s in LAYER_PARAM_SUFFIXES])
    return units


def load_adam_state_cpu(actor_dir: str, layout):
    shards = [
        torch.load(f"{actor_dir}/optim_world_size_{WORLD}_rank_{r}.pt", map_location="cpu", weights_only=False)
        for r in range(WORLD)
    ]
    assert len(shards[0]["state"]) == len(layout)
    step0 = None
    for r in range(WORLD):
        vals = {float(shards[r]["state"][k]["step"]) for k in shards[r]["state"]}
        assert len(vals) == 1
        v = vals.pop()
        step0 = v if step0 is None else step0
        assert abs(v - step0) < 1e-6
    m_by_name, v_by_name = {}, {}
    for ui, parts in enumerate(layout):
        flat_m = torch.cat([shards[r]["state"][ui]["exp_avg"] for r in range(WORLD)], dim=0)
        flat_v = torch.cat([shards[r]["state"][ui]["exp_avg_sq"] for r in range(WORLD)], dim=0)
        total = sum(n for _, n in parts)
        assert flat_m.numel() == total, f"unit {ui}: {flat_m.numel()} != {total}"
        off = 0
        for name, n in parts:
            m_by_name[name] = flat_m[off:off + n].clone()
            v_by_name[name] = flat_v[off:off + n].clone()
            off += n
    pg = dict(shards[0]["param_groups"][0])
    return {"m": m_by_name, "v": v_by_name, "step": int(step0), "param_group": pg}


# ------------------------------------------------------------------ snapshot


@dataclass
class Snapshot:
    tensors: dict
    non_tensor: dict
    loss_contract: dict
    rows: int
    groups: list

    @classmethod
    def load(cls, path: str):
        d = torch.load(path, map_location="cpu", weights_only=False)
        with open(path.replace(".pt", ".meta.json")) as f:
            meta = json.load(f)
        uid = d["non_tensor"]["uid"]
        sids = [str(s) for s in d["non_tensor"]["sample_id"]]
        by_sid = {}
        for i in range(d["row_count"]):
            by_sid.setdefault(sids[i], []).append(i)
        # verified: 64 samples x 8 rows; rows of one group are NOT contiguous
        # (the batch enters update_actor in a structured permuted order), so
        # groups are keyed by sample_id over sorted row indices. Cells are
        # formed per substep downstream (a group's rows can straddle the
        # substep/32-row mini-batch boundary: ~9/64 per step, recorded).
        assert len(by_sid) == 64 and all(len(v) == 8 for v in by_sid.values())
        groups = [sorted(v) for v in by_sid.values()]
        groups.sort(key=lambda g: g[0])
        return cls(tensors=d["tensors"], non_tensor=d["non_tensor"], loss_contract=meta["loss_contract"],
                   rows=d["row_count"], groups=groups)

    def rows_of_substep(self, substep: int) -> list[int]:
        return [i for i in range(self.rows) if (i % 64) // 32 == substep - 1]

    def micro_weight_per_row(self, substep: int) -> np.ndarray:
        """verl token-mean: each 4-row micro normalizes by its own token
        count; micro losses average over the rank's n_micros micros."""
        rows = self.rows_of_substep(substep)
        assert len(rows) % 4 == 0
        rm = self.tensors["response_mask"]
        w = np.zeros(self.rows, dtype=np.float64)
        n_micros = len(rows) // 4
        for r0 in range(0, len(rows), 4):
            micro = rows[r0:r0 + 4]
            T = int(rm[micro].sum())
            for r in micro:
                w[r] = 1.0 / (n_micros * T)
        return w


# ---------------------------------------------------------------- probe bank


@dataclass
class ProbeRecord:
    response_id: str
    sample_id: str
    difficulty: str
    correct: bool
    input_ids: np.ndarray
    targets: np.ndarray
    read_pos: np.ndarray


@dataclass
class ProbeBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    row_read_pos: list
    row_targets: list
    index: list  # global probe ids per batch row


def load_probe_bank(path: str, limit: int | None = None) -> list[ProbeRecord]:
    recs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ids = np.asarray(r["input_ids"], dtype=np.int64)
            t_idx = np.asarray(r["response_content_target_indices"], dtype=np.int64)
            recs.append(ProbeRecord(
                response_id=r["response_id"], sample_id=r["sample_id"], difficulty=r["difficulty_initial"],
                correct=float(r.get("source_score", -1)) > 0, input_ids=ids,
                targets=ids[t_idx], read_pos=t_idx - 1))
            if limit and len(recs) >= limit:
                break
    return recs


def collate_probes(recs: list[ProbeRecord], batch_size: int, device,
                   batch_token2_budget: float = 1.2e7) -> list[ProbeBatch]:
    """Length-homogeneous batches. A batch of B rows with max length L must
    satisfy B * L^2 <= budget: the jvp tangent pass runs MATH-sdpa without
    checkpointing, so its peak activation scales with B*L^2 (batch 1 at
    L=3300 tokens ~= 30GB is the reference point of the default budget)."""
    batches = []
    cur = []
    cur_max = 0
    for gi, r in enumerate(recs):  # recs pre-sorted by len ascending
        L = len(r.input_ids)
        new_max = max(cur_max, L)
        if cur and ((len(cur) + 1) * new_max * new_max > batch_token2_budget
                    or len(cur) >= batch_size):
            batches.append(cur)
            cur, cur_max = [], 0
            new_max = L
        cur.append((gi, r))
        cur_max = new_max
    if cur:
        batches.append(cur)
    out = []
    for chunk in batches:
        L = max(len(r.input_ids) for _, r in chunk)
        ids = torch.zeros(len(chunk), L, dtype=torch.long)
        am = torch.zeros(len(chunk), L, dtype=torch.long)
        rp, tg, ix = [], [], []
        for i, (gi, r) in enumerate(chunk):
            n = len(r.input_ids)
            ids[i, L - n:] = torch.from_numpy(r.input_ids)
            am[i, L - n:] = 1
            rp.append(torch.from_numpy(r.read_pos + (L - n)))
            tg.append(torch.from_numpy(r.targets))
            ix.append(gi)
        ids, am = ids.to(device), am.to(device)
        pos = (am.cumsum(-1) - 1).clamp_min_(0)
        out.append(ProbeBatch(input_ids=ids, attention_mask=am, position_ids=pos,
                              row_read_pos=rp, row_targets=[t.to(device) for t in tg], index=ix))
    return out


# ------------------------------------------------------------------- AdamW


def adamw_delta_final(g: dict, m: dict, v: dict, step: int, lr: float, betas, eps: float, wd: float,
                      theta: dict | None = None):
    """Exact torch.optim.AdamW single-tensor step (functional, immutable m/v).

    delta includes decoupled weight decay (theta required for wd). Batched
    calls pass theta=None to omit the wd term. Returns (delta, m1, v1, t)."""
    t = step + 1
    b1, b2 = betas
    bc1 = 1 - b1 ** t
    bc2 = 1 - b2 ** t
    delta, m1, v1 = {}, {}, {}
    with torch.no_grad():
        for k, gk in g.items():
            mk = m[k] * b1
            mk += gk * (1 - b1)
            vk = v[k] * b2
            vk += torch.square(gk) * (1 - b2)
            denom = (vk / bc2).sqrt().clamp_min_(1e-30).add_(eps)
            d = mk / denom
            d = d * (-lr / bc1)
            if wd and theta is not None:
                d = d + theta[k] * (-lr * wd)
            delta[k], m1[k], v1[k] = d, mk, vk
    return delta, m1, v1, t


def adamw_step_theta_(tree: dict, g: dict | None, m: dict, v: dict, step: int, lr: float,
                      betas, eps: float, wd: float, advance: bool = False):
    """Per-tensor in-place AdamW theta update (exact torch single-tensor math).

    advance=True also advances m/v in place (batch/substep end); advance=False
    leaves m/v untouched (per-sample passes: the realized state stays the
    substep anchor, one-sample semantics). g=None means a zero gradient
    (momentum+wd drift readout). Per-tensor temporaries only; peak overhead
    ~2-3x largest single tensor (~0.93GB), keeping one process within ~50GB.
    """
    t = step + 1
    b1, b2 = betas
    bc1 = 1 - b1 ** t
    bc2 = 1 - b2 ** t
    with torch.no_grad():
        for k in tree:
            p = tree[k]
            if g is None:
                gk = torch.zeros_like(p)
            else:
                gk = g[k]
            if advance:
                mk = m[k]
                mk.mul_(b1).add_(gk, alpha=1 - b1)
                vk = v[k]
                vk.mul_(b2).addcmul_(gk, gk, value=1 - b2)
            else:
                mk = m[k].mul(b1).add_(gk, alpha=1 - b1)
                vk = v[k].mul(b2).addcmul_(gk, gk, value=1 - b2)
            denom = (vk / bc2).sqrt().clamp_min(1e-30).add_(eps)
            d = mk.div(denom).mul(-lr / bc1)
            if wd:
                d = d.add(p, alpha=-lr * wd)
            p.add_(d)


def realized_delta_cpu(tree: dict, g_x_cpu: dict, m: dict, v: dict, step: int, lr: float,
                       betas, eps: float, wd: float):
    """Recompute a per-sample realized AdamW delta per tensor (m/v untouched),
    returning {name: cpu tensor} and the total delta norm."""
    t = step + 1
    b1, b2 = betas
    bc1 = 1 - b1 ** t
    bc2 = 1 - b2 ** t
    out = {}
    sq = 0.0
    with torch.no_grad():
        for k in tree:
            p = tree[k]
            dev = p.device
            gk = g_x_cpu[k].to(dev, non_blocking=True)
            mk = m[k].mul(b1).add_(gk, alpha=1 - b1)
            vk = v[k].mul(b2).addcmul_(gk, gk, value=1 - b2)
            denom = (vk / bc2).sqrt().clamp_min(1e-30).add_(eps)
            d = mk.div(denom).mul(-lr / bc1)
            if wd:
                d = d.add(p, alpha=-lr * wd)
            sq += float(d.square().sum())
            out[k] = d.cpu()
    return out, math.sqrt(sq)


def precond_scale(v_batch: dict, step: int, lr: float, betas, eps: float):
    """M_tau coordinate scale: lr*(1-b1)/bc1 / (sqrt(v_next/bc2) + eps_eff).

    eps_eff is RELATIVE (eps x mean sqrt-second-moment of the tensor): the
    additive-eps variant gains up to lr/eps ~ 300x on coordinates with
    |g_batch| << eps; a random sketch direction then lets those unsubstantiated
    coordinates dominate ||M J^T z||, so K would measure eps-plateau geometry
    instead of transfer capacity. The realized-I path (adamw_delta_final)
    keeps torch's exact additive eps (its numerator carries g_x and cannot
    blow up); only the linear/sketched operator M uses the floored variant.
    """
    t = step + 1
    b1, b2 = betas
    bc1 = 1 - b1 ** t
    bc2 = 1 - b2 ** t
    coef = lr * (1 - b1) / bc1
    out = {}
    with torch.no_grad():
        for k, v in v_batch.items():
            s = (v / bc2).sqrt().clamp_min(1e-30)
            eps_eff = eps * s.mean()
            s = s.add_(eps_eff)
            out[k] = s.reciprocal_().mul_(coef)
    return out


# ------------------------------------------------------------------- model


class TwinModel:
    """fp32 master twin; group passes run under bf16 autocast (training path),
    probe readouts run fp32. Tied lm_head counts as one parameter."""

    def __init__(self, device: str):
        from transformers import AutoModelForCausalLM
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32,
                                                          attn_implementation="sdpa")
        self.model.config.attention_dropout = 0.0
        self.model.to(device)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # keep train() permanently: engages checkpointing for graph passes and
        # leaves no algebraic dropout (attention_dropout=0).
        self.model.train()
        cfg = self.model.config
        self.n_layers = cfg.num_hidden_layers
        assert cfg.tie_word_embeddings
        assert self.model.lm_head.weight.data_ptr() == self.model.model.embed_tokens.weight.data_ptr()
        self.W = self.model.model.embed_tokens.weight
        tree, seen = {}, set()
        for name, p in self.model.named_parameters():
            if p.data_ptr() in seen or not p.requires_grad:
                continue
            seen.add(p.data_ptr())
            tree[name] = p
        self.param_tree = tree
        self.names = list(tree)

    def load_full_state(self, state: dict[str, torch.Tensor]):
        sd = {k: v for k, v in state.items() if k != "lm_head.weight"}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert set(missing) <= {"lm_head.weight"}, missing
        assert self.model.lm_head.weight.data_ptr() == self.model.model.embed_tokens.weight.data_ptr()

    def trunk_hidden(self, input_ids, attention_mask, position_ids, with_graph: bool, bf16: bool):
        ctx_grad = torch.enable_grad() if with_graph else torch.no_grad()
        ctx_amp = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else torch.autocast("cuda", enabled=False)
        with ctx_grad, ctx_amp:
            out = self.model.model(input_ids=input_ids, attention_mask=attention_mask,
                                   position_ids=position_ids, use_cache=False)
        return out.last_hidden_state

    def set_checkpointing(self, enabled: bool):
        if enabled:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            self.model.gradient_checkpointing_disable()
        self.model.train()

    def snapshot_weights(self, device: str | None = None):
        if device is None:
            return {k: p.detach().clone() for k, p in self.param_tree.items()}
        return {k: p.detach().to(device, copy=True) for k, p in self.param_tree.items()}

    def restore_weights(self, stash: dict):
        with torch.no_grad():
            for k, p in self.param_tree.items():
                p.copy_(stash[k])

    def apply_delta(self, delta: dict):
        with torch.no_grad():
            for k, p in self.param_tree.items():
                p.add_(delta[k])


# -------------------------------------------------------- probe-bank readout


class ProbeReadout:
    """Anchor cache (fp32) + variant passes + K-scratch jvp passes.

    Per read position of every probe record we cache anchor hidden h_tau and
    anchor (lse, target_logit). variant passes recompute the trunk at the
    currently-perturbed weights and stream chunk reductions:
      realized: || log pi_plus - log pi_tau ||^2 per position (full vocab)
      linear:   || (I - 1 pi_tau^T) (u_plus - u_tau) ||^2 per position
      target:   Delta log p of the bank target token
    All reductions scatter-add into per-GLOBAL-probe accumulators and also
    keep per-position vectors for gate-D correlations.
    """

    def __init__(self, twin: TwinModel, probe_batches: list[ProbeBatch], n_probes: int, device):
        self.twin = twin
        self.batches = probe_batches
        self.n_probes = n_probes
        self.device = device
        self._anchor_W = None
        self._entries = []

    def build_anchor(self):
        t = self.twin
        self._entries = []  # reset per substep anchor
        self._anchor_W = t.W.detach().clone()
        for pb in self.batches:
            h = t.trunk_hidden(pb.input_ids, pb.attention_mask, pb.position_ids, with_graph=False, bf16=False)
            hs, rows = [], []
            for i in range(h.shape[0]):
                pos = pb.row_read_pos[i].to(h.device)
                hs.append(h[i, pos])
                rows.append(torch.full_like(pos, i))
            e = {
                "h": torch.cat(hs, 0).float(),
                "row": torch.cat(rows, 0),
                "target": torch.cat([t3 for t3 in pb.row_targets], 0),
                "b": h.shape[0],
            }
            e["gid"] = torch.tensor(pb.index, device=h.device)[e["row"]]
            lse, tlog = [], []
            n = e["h"].shape[0]
            for s0 in range(0, n, POS_CHUNK):
                sl = slice(s0, min(s0 + POS_CHUNK, n))
                u = e["h"][sl] @ self._anchor_W.t()
                lse.append(torch.logsumexp(u, dim=-1))
                tlog.append(u.gather(1, e["target"][sl].to(u.device).unsqueeze(1)).squeeze(1))
            e["lse"] = torch.cat(lse, 0)
            e["tlogit"] = torch.cat(tlog, 0)
            self._entries.append(e)

    def _select(self, h, batch, e):
        rpos = [batch.row_read_pos[i].to(self.device) for i in range(e["b"])]
        csel = torch.cat(rpos, 0)
        rowsel = torch.cat([torch.full_like(p, i) for i, p in enumerate(rpos)], 0)
        return h[rowsel, csel].float(), e["gid"]

    @torch.no_grad()
    def variant_pass(self):
        """Readout at current twin weights. Returns (acc, pos_dlogp):
        acc: {key: [n_probes] fp64} with
          posnorm (sum per-position ||dlog pi||), lin (sum squares of linear),
          dlogp (sum target delta log p), npos.
        pos_dlogp: [N_positions] fp32 target Delta log p (gate D).
        """
        t = self.twin
        acc = {k: torch.zeros(self.n_probes, device=self.device, dtype=torch.float64)
               for k in ("posnorm", "lin2", "dlogp", "npos")}
        pos_dlogp_all = []
        for batch, e in zip(self.batches, self._entries):
            h_plus = t.trunk_hidden(batch.input_ids, batch.attention_mask, batch.position_ids,
                                    with_graph=False, bf16=False)
            h_sel, gid = self._select(h_plus, batch, e)
            n = h_sel.shape[0]
            posnorm = torch.empty(n, device=self.device, dtype=torch.float32)
            lin2 = torch.empty(n, device=self.device, dtype=torch.float32)
            dlogp = torch.empty(n, device=self.device, dtype=torch.float32)
            for s0 in range(0, n, POS_CHUNK):
                sl = slice(s0, min(s0 + POS_CHUNK, n))
                u_plus = h_sel[sl] @ t.W.t()
                u_tau = e["h"][sl] @ self._anchor_W.t()
                dlse = torch.logsumexp(u_plus, dim=-1) - e["lse"][sl]
                v = u_plus - u_tau
                pi = torch.softmax(u_tau, dim=-1)
                m_lin = (v * pi).sum(dim=-1, keepdim=True)
                w_lin = v - m_lin
                z = u_plus - u_tau - dlse.unsqueeze(1)
                posnorm[sl] = z.pow(2).sum(dim=-1).float().sqrt()
                lin2[sl] = w_lin.pow(2).sum(dim=-1).float()
                tp = u_plus.gather(1, e["target"][sl].to(u_plus.device).unsqueeze(1)).squeeze(1)
                dlogp[sl] = (tp - e["tlogit"][sl] - dlse).float()
            pos_dlogp_all.append(dlogp)
            acc["posnorm"].index_add_(0, gid, posnorm.double())
            acc["lin2"].index_add_(0, gid, lin2.double())
            acc["dlogp"].index_add_(0, gid, dlogp.double())
            acc["npos"].index_add_(0, gid, torch.ones_like(posnorm).double())
        return acc, torch.cat(pos_dlogp_all)

    def tangent_pass(self, tangent_by_name: dict, want_first_order: bool = False):
        """Dual trunk forward (jvp) with per-(global-)name tangents.

        Per-probe reductions over read positions:
          u2: sum ||Delta u||^2  (K_T sketch / Frobenius terms)
          lin2 / lin_dlogp: FIRST-ORDER Delta log pi of the tangent, i.e.
            T_tau(o) J (tangent): (I - 1 pi^T) Delta u, and its target-token
            value Delta u[y] - <pi, Delta u>  (gate D reference).
        want_first_order=False returns only u2 (K sketches).
        """
        from torch.func import functional_call, jvp
        self.twin.set_checkpointing(False)   # forward AD vs checkpoint
        try:
            return self._tangent_pass_impl(tangent_by_name, functional_call, jvp, want_first_order)
        finally:
            self.twin.set_checkpointing(True)

    def _tangent_pass_impl(self, tangent_by_name, functional_call, jvp, want_first_order):
        t = self.twin
        u2 = torch.zeros(self.n_probes, device=self.device, dtype=torch.float64)
        if want_first_order:
            lin2 = torch.zeros(self.n_probes, device=self.device, dtype=torch.float64)
            lin_dlogp = torch.zeros(self.n_probes, device=self.device, dtype=torch.float64)
            lin_dlogp_pos = []
        trunk_tan = {}
        for name, tan in tangent_by_name.items():
            key = "embed_tokens.weight" if name == "model.embed_tokens.weight" else name[len("model."):]
            trunk_tan[key] = tan
        for batch, e in zip(self.batches, self._entries):
            rpos = [batch.row_read_pos[i].to(self.device) for i in range(e["b"])]
            csel = torch.cat(rpos, 0)
            rowsel = torch.cat([torch.full_like(p, i) for i, p in enumerate(rpos)], 0)

            def fwd(pd):
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel([SDPBackend.MATH]):  # forward-AD-safe backend
                    o = functional_call(self.twin.model.model, pd,
                                        (batch.input_ids, batch.attention_mask, batch.position_ids),
                                        {"use_cache": False})
                return o.last_hidden_state

            primals = {k: dict(self.twin.model.model.named_parameters())[k].detach() for k in trunk_tan}
            h, dh = jvp(fwd, (primals,), (dict(trunk_tan),))
            with torch.no_grad():
                self._reduce_tangent_batch(h, dh, rowsel, csel, e, trunk_tan, u2,
                                           lin2 if want_first_order else None,
                                           lin_dlogp if want_first_order else None,
                                           lin_dlogp_pos if want_first_order else None)
        if not want_first_order:
            return u2
        return u2, lin2, lin_dlogp, torch.cat(lin_dlogp_pos)

    def _reduce_tangent_batch(self, h, dh, rowsel, csel, e, trunk_tan, u2, lin2, lin_dlogp,
                              lin_dlogp_pos):
        t = self.twin
        h_sel = h[rowsel, csel].float()
        dh_sel = dh[rowsel, csel].float()
        gid = e["gid"]
        n = h_sel.shape[0]
        acc = torch.empty(n, device=self.device, dtype=torch.float32)
        dW = trunk_tan.get("embed_tokens.weight")
        want_first_order = lin2 is not None
        if want_first_order:
            acc_lin = torch.empty(n, device=self.device, dtype=torch.float32)
            acc_tgt = torch.empty(n, device=self.device, dtype=torch.float32)
        for s0 in range(0, n, POS_CHUNK):
            sl = slice(s0, min(s0 + POS_CHUNK, n))
            du = dh_sel[sl] @ t.W.t()
            if dW is not None:
                du = du + h_sel[sl] @ dW.t()
            acc[sl] = du.pow(2).sum(dim=-1).float()
            if want_first_order:
                u_tau = e["h"][sl] @ self._anchor_W.t()
                pi = torch.softmax(u_tau, dim=-1)
                ip = (du * pi).sum(dim=-1, keepdim=True)
                z = du - ip
                acc_lin[sl] = z.pow(2).sum(dim=-1).float()
                acc_tgt[sl] = (du.gather(
                    1, e["target"][sl].to(du.device).unsqueeze(1)).squeeze(1) - ip.squeeze(1)).float()
        u2.index_add_(0, gid, acc.double())
        if want_first_order:
            lin2.index_add_(0, gid, acc_lin.double())
            lin_dlogp.index_add_(0, gid, acc_tgt.double())
            lin_dlogp_pos.append(acc_tgt)

    @property
    def anchor_W(self):
        return self._anchor_W


# ----------------------------------------------------------- group machinery


@dataclass
class GroupInfo:
    idx: int
    rows: list
    sample_id: str
    uid: str
    difficulty_layer: str
    p0: float
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    read_cols: list
    target_tokens: list
    row_offsets: list  # per row: start token index in flat arrays
    resp_token_count: int


def prepare_groups(snap: Snapshot, substep: int, device) -> list[GroupInfo]:
    """One GroupInfo per (sample, substep) cell = the rows of that group
    consumed by this substep. Cells cover the substep exactly once."""
    t = snap.tensors
    nt = snap.non_tensor
    out = []
    for gi, rows_full in enumerate(snap.groups):
        rows = [r for r in rows_full if (r % 64) // 32 == substep - 1]
        if not rows:
            continue
        full = len(rows) == len(rows_full)
        read_cols, tgt, offs = [], [], []
        n_tok = 0
        for r in rows:
            T = int(t["response_mask"][r].sum())
            read_cols.append(torch.arange(PROMPT_COLS - 1, PROMPT_COLS - 1 + T, device=device))
            tgt.append(t["responses"][r][:T].to(device))
            offs.append((r, n_tok, T))
            n_tok += T
        out.append(GroupInfo(
            idx=gi, rows=rows, sample_id=str(nt["sample_id"][rows[0]]), uid=str(nt["uid"][rows[0]]),
            difficulty_layer=str(nt["difficulty_layer"][rows[0]]), p0=float(nt["difficulty_success_rate"][rows[0]]),
            input_ids=t["input_ids"][rows].to(device), attention_mask=t["attention_mask"][rows].to(device),
            position_ids=t["position_ids"][rows].to(device), read_cols=read_cols, target_tokens=tgt,
            row_offsets=offs, resp_token_count=n_tok))
    return [g for g in out]


def token_meta(snap: Snapshot, substep: int, device):
    t = snap.tensors
    w = snap.micro_weight_per_row(substep)
    out = {}
    for gi, rows_full in enumerate(snap.groups):
        for r in rows_full:
            if (r % 64) // 32 != substep - 1:
                continue
            T = int(t["response_mask"][r].sum())
            out[r] = {
                "w": float(w[r]),
                "adv": t["advantages"][r][:T].float().to(device),
                "old": t["old_log_probs"][r][:T].float().to(device),
                "ref": t["ref_log_prob"][r][:T].float().to(device),
            }
    return out


@dataclass
class SigStats:
    S_tokmean: float
    S_realized: float
    S_pg: float
    S_kl: float
    n_tokens: int
    clip_hits: int


def _row_weights(ginfo, token_meta_dict, device):
    return torch.tensor([token_meta_dict[r]["w"] for r in ginfo.rows], device=device)


@torch.no_grad()
def group_stats_pass(twin: TwinModel, ginfo: GroupInfo, token_meta_dict: dict, beta_kl: float) -> SigStats:
    """bf16 trunk + fp32 head stats: per-token c_t, ||G_t||^2 components."""
    t = twin
    h = t.trunk_hidden(ginfo.input_ids, ginfo.attention_mask, ginfo.position_ids, with_graph=False, bf16=True)
    rowsel = torch.cat([torch.full_like(c, i, device=t.device) for i, c in enumerate(ginfo.read_cols)], 0)
    colsel = torch.cat(ginfo.read_cols, 0)
    tgt = torch.cat(ginfo.target_tokens, 0)
    h_sel = h[rowsel, colsel].float()
    advs = torch.cat([token_meta_dict[r]["adv"] for r in ginfo.rows], 0)
    olds = torch.cat([token_meta_dict[r]["old"] for r in ginfo.rows], 0)
    refs = torch.cat([token_meta_dict[r]["ref"] for r in ginfo.rows], 0)
    w_rows = _row_weights(ginfo, token_meta_dict, t.device)
    # per-row token weight per flat token
    w_tok = torch.cat([w_rows[i].expand(len(ginfo.read_cols[i])) for i in range(len(ginfo.rows))], 0)
    n = h_sel.shape[0]
    per_tok_S2 = torch.zeros(n, device=t.device)
    c_pg2 = torch.zeros(n, device=t.device)
    c_kl2 = torch.zeros(n, device=t.device)
    clip_hits = 0
    for s0 in range(0, n, POS_CHUNK):
        sl = slice(s0, min(s0 + POS_CHUNK, n))
        u = h_sel[sl] @ t.W.t()
        raw = u.gather(1, tgt[sl].unsqueeze(1)).squeeze(1)
        lse = torch.logsumexp(u, dim=-1)
        l = raw - lse  # token log-prob
        prob_y = l.exp()
        pi2 = torch.softmax(u, dim=-1).pow(2).sum(-1)
        ratio = (l - olds[sl]).exp()
        bad = (ratio <= 1 - CLIP) | (ratio >= 1 + CLIP) | (ratio >= DUAL_CLIP_C)
        clip_hits += int(bad.sum())
        c_pg = -advs[sl] * ratio
        c_kl = beta_kl * (1 - (refs[sl] - l).exp())
        vterm = 1 - 2 * prob_y + pi2
        per_tok_S2[sl] = (c_pg + c_kl).pow(2) * vterm
        c_pg2[sl] = c_pg.pow(2) * vterm
        c_kl2[sl] = (c_kl.pow(2)) * vterm
    S_tokmean = float(per_tok_S2.sum().sqrt() / ginfo.resp_token_count)
    S_realized = float((per_tok_S2 * w_tok * w_tok).sum().sqrt())
    S_pg = float(c_pg2.sum().sqrt() / ginfo.resp_token_count)
    S_kl = float(c_kl2.sum().sqrt() / ginfo.resp_token_count)
    return SigStats(S_tokmean, S_realized, S_pg, S_kl, n, clip_hits)


def group_backward(twin: TwinModel, ginfo: GroupInfo, token_meta_dict: dict, beta_kl: float,
                   mode: str, gen: torch.Generator | None = None):
    """Graph pass with planted cotangent at read hiddens.

    mode 'signal': cotan = c_t*(delta - pi) @ W (realized-weighted c);
    mode 'sketch': cotan = z @ W with z ~ N(0,I) per read logit.
    Head-role gradient of the tied embed is accumulated manually
    (q^T h chunk outer products) and added to the autograd (lookup-role) grad.
    """
    assert mode in ("signal", "sketch")
    t = twin
    h = t.trunk_hidden(ginfo.input_ids, ginfo.attention_mask, ginfo.position_ids, with_graph=True, bf16=True)
    rowsel = torch.cat([torch.full_like(c, i, device=t.device) for i, c in enumerate(ginfo.read_cols)], 0)
    colsel = torch.cat(ginfo.read_cols, 0)
    tgt = torch.cat(ginfo.target_tokens, 0)
    h_sel = h[rowsel, colsel]  # requires grad (bf16)
    n = h_sel.shape[0]
    advs = torch.cat([token_meta_dict[r]["adv"] for r in ginfo.rows], 0)
    olds = torch.cat([token_meta_dict[r]["old"] for r in ginfo.rows], 0)
    refs = torch.cat([token_meta_dict[r]["ref"] for r in ginfo.rows], 0)
    w_rows = _row_weights(ginfo, token_meta_dict, t.device)
    w_tok = torch.cat([w_rows[i].expand(len(ginfo.read_cols[i])) for i in range(len(ginfo.rows))], 0)
    cotan = torch.empty(n, h_sel.shape[-1], device=t.device, dtype=torch.float32)
    head_gradW = torch.zeros_like(t.W)
    for s0 in range(0, n, POS_CHUNK):
        sl = slice(s0, min(s0 + POS_CHUNK, n))
        with torch.no_grad():
            u = h_sel[sl].detach().float() @ t.W.t()
            if mode == "signal":
                raw = u.gather(1, tgt[sl].unsqueeze(1)).squeeze(1)
                lse = torch.logsumexp(u, dim=-1)
                l = raw - lse  # token log-prob
                ratio = (l - olds[sl]).exp()
                c = (-advs[sl] * ratio + beta_kl * (1 - (refs[sl] - l).exp())) * w_tok[sl]
                pi = torch.softmax(u, dim=-1)
                q = -pi
                q = q.scatter(-1, tgt[sl].unsqueeze(1), 1 - pi.gather(-1, tgt[sl].unsqueeze(1)))
                q = q * c.unsqueeze(1)
            else:
                z = torch.randn(h_sel[sl].shape[0], t.W.shape[0], device=t.device, generator=gen)
                q = z
            head_gradW += q.t() @ h_sel[sl].detach().float()
            cotan[sl] = q @ t.W
    params = [t.param_tree[name] for name in t.names]
    grads = torch.autograd.grad(outputs=[h_sel], inputs=params, grad_outputs=[cotan.to(h_sel.dtype)],
                                allow_unused=True)
    out = {}
    for name, gr in zip(t.names, grads):
        gr = gr if gr is not None else torch.zeros_like(t.param_tree[name])
        gr = gr.float()
        if name == "model.embed_tokens.weight":
            gr = gr + head_gradW
        out[name] = gr
    return out


def joint_backward(twin: TwinModel, snap: Snapshot, rows: list, token_meta_dict: dict, beta_kl: float,
                   device, row_chunk: int = 8):
    """Joint gradient over all substep rows (gate B reference)."""
    t = twin
    acc = {k: torch.zeros_like(p) for k, p in twin.param_tree.items()}
    T_metric = snap.tensors["response_mask"]
    for r0 in range(0, len(rows), row_chunk):
        rows_c = rows[r0:r0 + min(row_chunk, len(rows) - r0)]
        read_cols = [torch.arange(PROMPT_COLS - 1, PROMPT_COLS - 1 + int(T_metric[r].sum()), device=device)
                     for r in rows_c]
        ginfo = GroupInfo(
            idx=-1, rows=rows_c, sample_id="", uid="", difficulty_layer="", p0=0.0,
            input_ids=snap.tensors["input_ids"][rows_c].to(device),
            attention_mask=snap.tensors["attention_mask"][rows_c].to(device),
            position_ids=snap.tensors["position_ids"][rows_c].to(device),
            read_cols=read_cols,
            target_tokens=[snap.tensors["responses"][r][:int(T_metric[r].sum())].to(device) for r in rows_c],
            row_offsets=[(r, 0, int(T_metric[r].sum())) for r in rows_c],
            resp_token_count=sum(int(T_metric[r].sum()) for r in rows_c))
        g = group_backward(twin, ginfo, token_meta_dict, beta_kl, "signal")
        for k in acc:
            acc[k].add_(g[k])
    return acc


def gateE_check(twin: TwinModel, ginfo: GroupInfo, token_meta_dict: dict, beta_kl: float,
                clip_low: float, clip_high: float) -> float:
    """Closed-form G vs autograd through the native verl per-token loss on the
    same forward. Both use the same bf16 logits, isolating formula errors."""
    t = twin
    h = t.trunk_hidden(ginfo.input_ids, ginfo.attention_mask, ginfo.position_ids, with_graph=True, bf16=True)
    rowsel = torch.cat([torch.full_like(c, i, device=t.device) for i, c in enumerate(ginfo.read_cols)], 0)
    colsel = torch.cat(ginfo.read_cols, 0)
    tgt = torch.cat(ginfo.target_tokens, 0)
    h_sel = h[rowsel, colsel]
    advs = torch.cat([token_meta_dict[r]["adv"] for r in ginfo.rows], 0)
    olds = torch.cat([token_meta_dict[r]["old"] for r in ginfo.rows], 0)
    refs = torch.cat([token_meta_dict[r]["ref"] for r in ginfo.rows], 0)
    w_rows = _row_weights(ginfo, token_meta_dict, t.device)
    w_tok = torch.cat([w_rows[i].expand(len(ginfo.read_cols[i])) for i in range(len(ginfo.rows))], 0)
    worst = 0.0
    n = h_sel.shape[0]
    for s0 in range(0, n, POS_CHUNK):
        sl = slice(s0, min(s0 + POS_CHUNK, n))
        u = h_sel[sl].float() @ t.W.t()
        raw = u.gather(1, tgt[sl].unsqueeze(1)).squeeze(1)
        l = raw - torch.logsumexp(u, dim=-1)  # token log-prob
        neg_approx_kl = (l - olds[sl]).clamp(-20, 20)
        ratio = neg_approx_kl.exp()
        pg1 = -advs[sl] * ratio
        pg2 = -advs[sl] * ratio.clamp(1 - clip_low, 1 + clip_high)
        cpg1 = torch.maximum(pg1, pg2)
        pg3 = -advs[sl] * DUAL_CLIP_C
        cpg2 = torch.minimum(pg3, cpg1)
        pg_losses = torch.where(advs[sl] < 0, cpg2, cpg1)
        kl = (refs[sl] - l).clamp(-20, 20)
        kld = (kl.exp() - kl - 1).clamp(-10, 10)
        loss_tok = pg_losses + beta_kl * kld
        loss = (loss_tok * w_tok[sl]).sum()
        (g_auto,) = torch.autograd.grad(loss, u)
        with torch.no_grad():
            c = (-advs[sl] * ratio.detach() + beta_kl * (1 - kl.exp())) * w_tok[sl]
            pi = torch.softmax(u.detach(), dim=-1)
            q = -pi
            q = q.scatter(-1, tgt[sl].unsqueeze(1), 1 - pi.gather(-1, tgt[sl].unsqueeze(1)))
            g_closed = q * c.unsqueeze(1)
        denom = g_closed.abs().max().clamp_min(1e-9)
        worst = max(worst, float((g_auto - g_closed).abs().max() / denom))
    return worst


# ---------------------------------------------------------------- outputs


def _pa_list_type(pa):
    return pa.list_(pa.float32())


def to_parquet(rows: list[dict], path: str):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if not rows:
        return
    arrays = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        v0 = vals[0]
        if isinstance(v0, list):
            arrays[k] = pa.array(vals, type=pa.list_(pa.float32()))
        elif isinstance(v0, float):
            arrays[k] = pa.array(vals, type=pa.float64())
        elif isinstance(v0, str):
            arrays[k] = pa.array(vals, type=pa.string())
        elif isinstance(v0, (int, np.integer)):
            arrays[k] = pa.array(vals, type=pa.int64())
        elif isinstance(v0, (bool, np.bool_)):
            arrays[k] = pa.array(vals, type=pa.bool_())
        else:
            raise TypeError(f"{k}: {type(v0)}")
    pq.write_table(pa.table(arrays), path)


# ---------------------------------------------------------------------- run


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    fa, fb = a - a.mean(), b - b.mean()
    return float((fa * fb).sum() / (fa.norm() * fb.norm()).clamp_min(1e-30))


def memdebug_dump(tag: str, log, top: int = 8):
    """Histogram of live CUDA tensors (gc-walk) + allocator counters."""
    import collections
    import gc as _gc
    _gc.collect()
    torch.cuda.synchronize()
    hist = collections.Counter()
    total = 0
    for o in _gc.get_objects():
        try:
            if torch.is_tensor(o) and o.is_cuda:
                nb = o.numel() * o.element_size()
                hist[(nb, tuple(o.shape))] += 1
                total += nb
        except Exception:
            pass
    big = sorted(hist.items(), key=lambda kv: -kv[0][0] * kv[1])[:top]
    log(f"  memdebug[{tag}] live_cuda={total / 2**30:.1f}GB "
        f"alloc={torch.cuda.memory_allocated() / 2**30:.1f}GB "
        f"reserved={torch.cuda.memory_reserved() / 2**30:.1f}GB top="
        + str([(f"{int(k[0] / 2**20)}MB", k[1], v) for k, v in big]))


def run_analysis(args):
    device = args.device or "cuda"
    arm, step = args.arm, args.step
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.0f}s] {s}", flush=True)

    snap = Snapshot.load(snap_path(arm, step))
    lc = snap.loss_contract
    opt = lc["optimizer"]
    betas = tuple(opt["betas"])
    eps = float(opt["eps"])
    wd = float(opt["weight_decay"])
    beta_kl = float(lc["kl_loss_coef"]) if lc.get("use_kl_loss") else 0.0
    assert lc["loss_agg_mode"] == "token-mean" and lc["ppo_epochs"] == 1

    twin = TwinModel(device)
    if step == 1:
        lr = lr_at_trainer_step(1)
        anchor_desc = "base"
        m_state = {k: torch.zeros_like(p) for k, p in twin.param_tree.items()}
        v_state = {k: torch.zeros_like(p) for k, p in twin.param_tree.items()}
        adam_step = 0
    else:
        actor = actor_path(arm, step - 1)
        model_state = load_model_state_cpu(actor)
        layout = build_flat_layout(model_state, twin.n_layers)
        adam = load_adam_state_cpu(actor, layout)
        twin.load_full_state(model_state)
        del model_state
        # desharded optimizer state is flat per parameter; reshape to the
        # parameter tensors (the step-1 fresh-state path is already shaped)
        m_state = {k: adam["m"][k].to(device).view_as(twin.param_tree[k]) for k in twin.names}
        v_state = {k: adam["v"][k].to(device).view_as(twin.param_tree[k]) for k in twin.names}
        lr_expected = lr_at_trainer_step(step)
        lr_saved = float(adam["param_group"]["lr"])
        assert abs(lr_saved - lr_expected) < 1e-8, (lr_saved, lr_expected)
        lr = lr_expected
        adam_step = adam["step"]
        anchor_desc = actor
        # optimizer step bookkeeping check: trainer step tau anchor has 2(tau-1) steps
        assert adam_step == 2 * (step - 1), adam_step

    probe_recs = load_probe_bank(PROBE_BANK, limit=args.probe_limit)
    probe_recs.sort(key=lambda r: len(r.input_ids))  # length-homogeneous batches
    probe_order = {r.response_id: i for i, r in enumerate(probe_recs)}
    probe_batches = collate_probes(probe_recs, args.probe_batch_size, device,
                                   batch_token2_budget=args.probe_batch_budget)
    log(f"probe bank: {len(probe_recs)} responses in {len(probe_batches)} batches "
        f"(budget {args.probe_batch_budget:.1e} token^2)")
    pro = ProbeReadout(twin, probe_batches, len(probe_recs), device)

    # Amendment B (2026-09-22): the phase-2 tangent passes (K_T + gate D
    # first-order) run on a deterministic stratified subset of the bank
    # (every (difficulty x correctness) stratum subsampled by response_id
    # order) to halve the dominant jvp cost; variant readouts (I, I_lin,
    # drift, batch, gate A) keep the full bank. The subset preserves the
    # full bank's length-sorted relative order, so gate D's per-position
    # vectors align by masking the full-bank vector with subset membership.
    tangent_idx = list(range(len(probe_recs)))
    if args.tangent_probe_subset and args.tangent_probe_subset < len(probe_recs):
        by_stratum = {}
        for i, r in enumerate(probe_recs):
            by_stratum.setdefault((r.difficulty, r.correct), []).append(i)
        tangent_idx = []
        frac = args.tangent_probe_subset / len(probe_recs)
        for key in sorted(by_stratum):
            ids = sorted(by_stratum[key], key=lambda i: probe_recs[i].response_id)
            k = max(1, round(len(ids) * frac))
            tangent_idx.extend(ids[:: max(1, round(len(ids) / k))][:k])
        tangent_idx.sort()
    tangent_recs = [probe_recs[i] for i in tangent_idx]
    tangent_gid_set = set(tangent_idx)
    full_pos_mask = torch.tensor(
        [g in tangent_gid_set for pb in probe_batches for i, g in enumerate(pb.index)
         for _ in range(len(pb.row_read_pos[i]))],
        dtype=torch.bool)
    tangent_batches = collate_probes(tangent_recs, args.probe_batch_size, device,
                                     batch_token2_budget=args.probe_batch_budget)
    pro_t = ProbeReadout(twin, tangent_batches, len(tangent_recs), device)
    log(f"tangent subset: {len(tangent_recs)} responses "
        f"({sum(full_pos_mask).item()} read positions)")

    group_rows = []
    substep_meta = []
    for sub in (1, 2):
        pro.build_anchor()
        pro_t.build_anchor()
        g_sub = prepare_groups(snap, sub, device)
        tm = token_meta(snap, sub, device)
        g_sub = [g for g in g_sub if args.group_from <= g.idx < (args.group_limit + args.group_from
                 if args.group_limit else len(snap.groups))]
        log(f"sub={sub}: {len(g_sub)} groups, building stats + per-sample signals")

        if args.gate_E and sub == 1 and g_sub:
            short = min(g_sub, key=lambda g: g.resp_token_count)
            rel = gateE_check(twin, short, tm, beta_kl, lc["clip_ratio_low"], lc["clip_ratio_high"])
            log(f"gateE closed-form vs autograd rel: {rel:.3e}")
            substep_meta.append({"substep": sub, "gateE_rel": rel})
            assert rel < 5e-2, rel

        # -------- phase 1: stats, per-sample g_x, realized I probes, batch sum
        g_batch = {k: torch.zeros_like(p) for k, p in twin.param_tree.items()}
        group_cells = []
        store_gx = {}  # g_x CPU offload for phase 2 (linear variant)
        realized_pos_dlogp = {}
        clip_hits_total = 0
        for gi, ginfo in enumerate(g_sub):
            stats = group_stats_pass(twin, ginfo, tm, beta_kl)
            clip_hits_total += stats.clip_hits
            g_x = group_backward(twin, ginfo, tm, beta_kl, "signal")
            for k in g_batch:
                g_batch[k].add_(g_x[k])
            # per-sample realized one-step update (in place, m/v immutable);
            # stash on CPU: the variant pass transient peak must not carry a
            # second resident 6.2GB parameter copy
            stash = twin.snapshot_weights(device="cpu")
            adamw_step_theta_(twin.param_tree, g_x, m_state, v_state, adam_step, lr, betas, eps, wd)
            acc_r, dlogp_r = pro.variant_pass()
            twin.restore_weights(stash)
            store_gx[ginfo.idx] = {k: v.cpu() for k, v in g_x.items()}
            realized_pos_dlogp[ginfo.idx] = dlogp_r.cpu()
            npos = acc_r["npos"].clamp_min(1)
            cell = {
                "arm": arm, "trainer_step": step, "substep": sub, "group_idx": ginfo.idx,
                "sample_id": ginfo.sample_id, "uid": ginfo.uid,
                "difficulty_layer": ginfo.difficulty_layer, "p0": ginfo.p0,
                "n_rows": len(ginfo.rows),
                "n_tokens": stats.n_tokens,
                "S_tokmean": stats.S_tokmean, "S_realized": stats.S_realized,
                "S_pg": stats.S_pg, "S_kl": stats.S_kl,
                "I_pos_norm_per_probe": (acc_r["posnorm"] / npos).cpu().tolist(),
                "I_target_dlogp_per_probe": (acc_r["dlogp"] / npos).cpu().tolist(),
            }
            group_cells.append(cell)
            del g_x, stash, acc_r, dlogp_r
            if os.environ.get("XRL_UTD_MEMDEBUG"):
                import collections
                import gc as _gc
                _gc.collect()
                hist = collections.Counter()
                for o in _gc.get_objects():
                    try:
                        if torch.is_tensor(o) and o.is_cuda:
                            hist[(o.numel() * o.element_size(), tuple(o.shape))] += 1
                    except Exception:
                        pass
                big = sorted(hist.items(), key=lambda kv: -kv[0][0] * kv[1])[:4]
                log("  memdebug p1 top: " + str([(f"{int(k[0]/2**20)}MB", k[1], v) for k, v in big]) +
                    f" alloc={torch.cuda.memory_allocated()/2**30:.1f}")
            log(f"sub={sub} g{gi + 1}/{len(g_sub)} idx={ginfo.idx} S={stats.S_tokmean:.4e} "
                f"I={float(np.mean(cell['I_pos_norm_per_probe'])):.4e} "
                f"mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        # -------- gate B: joint backward over EXACTLY the processed cells' rows
        gate_rows = sorted(sum((list(g.rows) for g in g_sub), []))
        joint = joint_backward(twin, snap, gate_rows, tm, beta_kl, device)
        num = sum(float((g_batch[k] - joint[k]).pow(2).sum()) for k in joint) ** 0.5
        den = sum(float(joint[k].pow(2).sum()) for k in joint) ** 0.5
        gateB = num / max(den, 1e-30)
        log(f"gateB sub={sub}: rel={gateB:.3e} gradnorm={den:.4f} clip_hits={clip_hits_total}")
        # threshold 5e-2: bf16 batch-composition noise floor of the twin
        # (measured 1.04e-2 smoke; the planted cotan is quantized per element
        # independent of chunking, so weighting/bookkeeping errors would
        # appear at >>1 or ~O(1), not at this floor)
        assert gateB < 5e-2, gateB
        assert den < 1.0, den
        del joint

        # -------- M_tau from the batch second moment (frozen for this substep)
        v_next = {k: v_state[k] * betas[1] + g_batch[k].square() * (1 - betas[1]) for k in v_state}
        D = precond_scale(v_next, adam_step, lr, betas, eps)
        del v_next
        # g_batch is idle during phase 2 (needed again only for the final
        # batch update); park it on CPU to leave headroom for jvp transients
        g_batch = {k: v.cpu() for k, v in g_batch.items()}

        # -------- phase 2 (per group): directional transfer K_T + first-order
        # gate D + I_lin (paper -T K G readout under floored M) + K_F sketches.
        # Registered: K_T(x,o) = ||J_u(o) dtheta_x_hat|| with dtheta_x_hat the
        # unit-normalized realized per-sample one-step update direction is the
        # PRIMARY transfer metric (eps-free, cross-arm comparable); the
        # Frobenius operator sketch K_F under floored M_tau is secondary.
        for gi, ginfo in enumerate(g_sub):
            cell = group_cells[gi]
            # realized delta recomputed per tensor from the CPU g_x offload
            delta_cpu, dnorm = realized_delta_cpu(twin.param_tree, store_gx[ginfo.idx], m_state, v_state,
                                                 adam_step, lr, betas, eps, wd)
            tan = {k: delta_cpu[k].to(device) for k in delta_cpu}
            u2, lin2, lin_dlogp, dlin_pos = pro_t.tangent_pass(tan, want_first_order=True)
            del tan
            cell["KT_per_probe"] = (u2.float().sqrt() / max(dnorm, 1e-30)).cpu().tolist()
            cell["KT_mean"] = float((u2.float().sqrt() / max(dnorm, 1e-30)).mean())
            # gate D: realized per-position target dlogp vs first-order J(dtheta)
            # (realized vector is full-bank; mask to the tangent subset so the
            # two per-position sequences are index-aligned)
            dr = realized_pos_dlogp[ginfo.idx][full_pos_mask].to(device)
            cell["gateD_pearson_dlogp"] = pearson(dr, dlin_pos)
            cell["gateD_rel_resid_dlogp"] = float((dr - dlin_pos).norm() / dr.norm().clamp_min(1e-30))
            del dr, dlin_pos
            # I_lin: probe readout of theta - M_tau g_x (paper identity readout)
            g_x = {k: v.to(device) for k, v in store_gx[ginfo.idx].items()}
            stash = twin.snapshot_weights(device="cpu")
            lin_delta = {k: D[k] * g_x[k] * (-1.0) for k in g_x}
            twin.apply_delta(lin_delta)
            acc_l, dlogp_l = pro.variant_pass()
            twin.restore_weights(stash)
            npos = acc_l["npos"].clamp_min(1)
            cell["I_lin_pos_norm_per_probe"] = (acc_l["posnorm"] / npos).cpu().tolist()
            cell["I_lin_target_dlogp_per_probe"] = (acc_l["dlogp"] / npos).cpu().tolist()
            del g_x, lin_delta, stash, acc_l, dlogp_l
            # K_F sketches (secondary; floored M_tau). num_sketches=0 skips
            # them entirely: K_T (exact, realized-direction) is the primary
            # transfer metric, and each sketch costs a backward + a tangent
            # pass over the full bank.
            if args.num_sketches > 0:
                KF2 = torch.zeros(pro_t.n_probes, device=device, dtype=torch.float64)
                for si in range(args.num_sketches):
                    gen = torch.Generator(device=device)
                    gen.manual_seed(stable_seed(arm, step, sub, ginfo.idx, si))
                    vj = group_backward(twin, ginfo, tm, beta_kl, "sketch", gen=gen)
                    tangent = {k: D[k] * vj[k] for k in vj}
                    k2_s = pro_t.tangent_pass(tangent)
                    KF2 += k2_s
                    del vj, tangent
                KF2 /= args.num_sketches
                cell["KF_per_probe"] = KF2.float().sqrt().cpu().tolist()
                cell["KF_mean"] = float(KF2.float().sqrt().mean())
            else:
                cell["KF_per_probe"] = []
                cell["KF_mean"] = float("nan")
            del store_gx[ginfo.idx], delta_cpu
            log(f"sub={sub} g{gi + 1}/{len(g_sub)} KT={cell['KT_mean']:.4e} "
                f"gateD r={cell['gateD_pearson_dlogp']:.3f} (K phase) "
                f"mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
            if os.environ.get("XRL_UTD_MEMDEBUG"):
                memdebug_dump(f"p2-sub{sub}-g{gi}", log)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        # -------- shared-delta readouts: momentum+wd drift; full-batch update
        stash = twin.snapshot_weights(device="cpu")
        adamw_step_theta_(twin.param_tree, None, m_state, v_state, adam_step, lr, betas, eps, wd)
        acc_drift, _ = pro.variant_pass()
        twin.restore_weights(stash)
        # batch realized update: theta advances (substep-2 anchor / final) and
        # m/v advance in place; theta stays at the new anchor after this
        g_batch = {k: v.to(device) for k, v in g_batch.items()}
        adamw_step_theta_(twin.param_tree, g_batch, m_state, v_state, adam_step, lr, betas, eps, wd,
                          advance=True)
        acc_batch, _ = pro.variant_pass()
        npos_d = acc_drift["npos"].clamp_min(1)
        npos_b = acc_batch["npos"].clamp_min(1)
        sub_info = {
            "substep": sub, "lr": lr, "adam_step": adam_step, "grad_norm": den,
            "gateB_rel": gateB, "clip_hits": clip_hits_total,
            "I_drift_pos_norm_mean": float((acc_drift["posnorm"] / npos_d).mean()),
            "I_drift_target_dlogp_mean": float((acc_drift["dlogp"].sum() / acc_drift["npos"].sum())),
            "I_batch_pos_norm_mean": float((acc_batch["posnorm"] / npos_b).mean()),
            "I_batch_target_dlogp_mean": float((acc_batch["dlogp"].sum() / acc_batch["npos"].sum())),
        }
        substep_meta.append(sub_info)
        for c in group_cells:
            group_rows.append(c)
        adam_step += 1
        del stash, acc_drift, acc_batch, g_batch

    # -------- gate A: our twin (end of substep 2) vs actual checkpoint
    ours = {k: p.detach().clone() for k, p in twin.param_tree.items()}
    actual_state = load_model_state_cpu(actor_path(arm, step))
    twin.load_full_state(actual_state)
    del actual_state
    acc_actual, dlogp_actual = pro.variant_pass()
    with torch.no_grad():
        for k, p in twin.param_tree.items():
            p.copy_(ours[k])
    acc_pred, dlogp_pred = pro.variant_pass()
    npos_a = acc_actual["npos"].clamp_min(1)
    a = acc_actual["dlogp"] / npos_a
    p_ = acc_pred["dlogp"] / npos_a
    gA = {"pearson_dlogp_per_probe": pearson(a, p_),
          "rel_resid_dlogp": float((a - p_).norm() / a.norm().clamp_min(1e-30)),
          "sign_agree": float(((a - a.mean()).sign() == (p_ - p_.mean()).sign()).float().mean()),
          "posnorm_pearson": pearson(acc_actual["posnorm"] / npos_a, acc_pred["posnorm"] / npos_a)}
    actual_state = load_model_state_cpu(actor_path(arm, step))
    wnum, wden = 0.0, 0.0
    for k, v in ours.items():
        av = actual_state[k].float().to(v.device)
        wnum += float((v - av).pow(2).sum())
        wden += float(av.pow(2).sum())
    gA["weight_rel_to_theta"] = math.sqrt(wnum / max(wden, 1e-30))
    anchor_state = load_model_state_cpu(actor_path(arm, step - 1)) if step > 1 else None
    step_disp = 0.0
    for k, v in ours.items():
        if step > 1:
            step_disp += float((v - anchor_state[k].float().to(v.device)).pow(2).sum())
    gA["pred_actual_vs_our_step_disp"] = math.sqrt(wnum / max(step_disp, 1e-30)) if step > 1 else None
    log(f"gateA: {json.dumps(gA)}")
    substep_meta[-1]["gateA"] = gA

    # -------- write outputs
    to_parquet(group_rows, os.path.join(args.out_dir, f"groups_step{step:02d}.parquet"))
    summary = {
        "arm": arm, "step": step, "anchor": anchor_desc, "lr": lr, "betas": betas, "eps": eps, "wd": wd,
        "beta_kl": beta_kl, "n_probes": len(probe_recs), "num_sketches": args.num_sketches,
        "loss_contract": lc, "substep_meta": substep_meta,
        "probe_meta": [{"response_id": r.response_id, "sample_id": r.sample_id,
                        "difficulty": r.difficulty, "correct": r.correct} for r in probe_recs],
        "tangent_subset": {
            "size": len(tangent_recs),
            "indices": tangent_idx,
            "response_ids": [r.response_id for r in tangent_recs],
            "rule": "per (difficulty x correctness) stratum, response_id order, stride-subsampled",
        },
        "wall_s": time.time() - t0,
    }
    with open(os.path.join(args.out_dir, f"summary_step{step:02d}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    log(f"done -> {args.out_dir}")


def cmd_check_deshard(args):
    ref = torch.load(args.reference, map_location="cpu", weights_only=False)
    st = load_model_state_cpu(actor_path(args.arm, args.step))
    bad = 0
    for k, v in ref.items():
        if k == "lm_head.weight":
            continue
        if st[k].shape != v.shape or not torch.equal(st[k], v):
            print("MISMATCH", k)
            bad += 1
    print(f"deshard check: {'PASS' if bad == 0 else 'FAIL'} ({bad} bad of {len(ref)})")
    return 0 if bad == 0 else 1


def cmd_selftest_adam(args):
    import copy
    torch.manual_seed(0)
    shape = (5, 3)
    theta = [torch.randn(shape, dtype=torch.float64) for _ in range(3)]
    g = [torch.randn(shape, dtype=torch.float64) for _ in range(3)]
    m0 = [torch.randn(shape, dtype=torch.float64) * 0.3 for _ in range(3)]
    v0 = [(torch.randn(shape, dtype=torch.float64) * 0.2).abs() ** 2 for _ in range(3)]
    names = ["a", "b", "c"]
    ref = [torch.nn.Parameter(t.clone()) for t in theta]
    opt = torch.optim.AdamW(ref, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    for p, mm, vv in zip(ref, m0, v0):
        opt.state[p] = {"step": torch.tensor(3.0), "exp_avg": mm.clone(), "exp_avg_sq": vv.clone()}
    for p, gg in zip(ref, g):
        p.grad = gg.clone()
    opt.step()
    gd = {n: gi for n, gi in zip(names, g)}
    md = {n: mi for n, mi in zip(names, m0)}
    vd = {n: vi for n, vi in zip(names, v0)}
    th = {n: t for n, t in zip(names, theta)}
    delta, m1, v1, t = adamw_delta_final(gd, md, vd, 3, 1e-3, (0.9, 0.999), 1e-8, 1e-2, theta=th)
    for n in names:
        th[n] += delta[n]
    worst = max(float((p.detach() - th[n]).abs().max()) for p, n in zip(ref, names))
    print(f"adam selftest max abs diff vs torch.optim.AdamW: {worst:.3e}")
    return 0 if worst < 5e-15 else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True)
    r.add_argument("--step", type=int, required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--num-sketches", type=int, default=2)
    r.add_argument("--probe-limit", type=int, default=None)
    # the jvp tangent pass runs MATH-sdpa (forward-AD-safe) with no
    # checkpointing, so its peak activation scales with batch x seq^2;
    # batches are formed length-homogeneously under B*L^2 <= budget
    r.add_argument("--probe-batch-size", type=int, default=8)
    r.add_argument("--probe-batch-budget", type=float, default=1.2e7,
                   help="max rows x maxlen^2 per probe batch (jvp memory control)")
    r.add_argument("--tangent-probe-subset", type=int, default=64,
                   help="stratified subset size for phase-2 tangent passes (0 = full bank)")
    r.add_argument("--group-from", type=int, default=0)
    r.add_argument("--group-limit", type=int, default=None)
    r.add_argument("--gate-E", action="store_true")
    r.set_defaults(func=run_analysis)
    d = sub.add_parser("check-deshard")
    d.add_argument("--arm", default="frontier_only")
    d.add_argument("--step", type=int, default=1)
    d.add_argument("--reference",
                   default="/home/admin/analysis/EXP-006/d2_replay/actual_step1_fp32/anchor_full_model.pt")
    d.set_defaults(func=cmd_check_deshard)
    s = sub.add_parser("selftest-adam")
    s.set_defaults(func=cmd_selftest_adam)
    args = ap.parse_args()
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()