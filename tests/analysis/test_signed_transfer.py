"""Unit tests for xrl_analysis.signed_transfer (D2 group decomposition)."""

import json

import numpy as np
import pytest
import torch

from xrl_analysis.signed_transfer import (
    adamw_substep,
    compute_row_weights,
    decompose_substep,
    per_token_loss,
)

try:
    from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, kl_penalty

    HAS_VERL = True
except Exception:
    HAS_VERL = False


def _fake_snapshot(tmp_path, n=64, resp_len=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    prompt_len = 3
    seq_len = prompt_len + resp_len
    resp_tokens = torch.randint(2, resp_len + 1, (n,), generator=g)
    response_mask = torch.zeros(n, resp_len)
    for i, L in enumerate(resp_tokens.tolist()):
        response_mask[i, :L] = 1
    payload = {
        "tensors": {
            "input_ids": torch.randint(0, 100, (n, seq_len), generator=g),
            "attention_mask": torch.ones(n, seq_len),
            "position_ids": torch.arange(seq_len).repeat(n, 1),
            "responses": torch.randint(0, 100, (n, resp_len), generator=g),
            "old_log_probs": torch.randn(n, resp_len, generator=g) * 0.1 - 1.0,
            "ref_log_prob": torch.randn(n, resp_len, generator=g) * 0.1 - 1.0,
            "advantages": torch.randn(n, resp_len, generator=g),
            "response_mask": response_mask,
        },
        "non_tensor": {
            "uid": np.array([f"u{i // 2}" for i in range(n)], dtype=object),
            "difficulty_layer": np.array(["easy" if i % 2 else "hard" for i in range(n)], dtype=object),
        },
        "meta_info": {"temperature": 1.0},
        "row_count": n,
    }
    path = tmp_path / "snap.pt"
    torch.save(payload, path)
    return str(path)


def test_row_weights_layout(tmp_path):
    snap = _fake_snapshot(tmp_path, n=64)  # world_size=2 -> 32 rows/rank
    rows = compute_row_weights(snap, world_size=2)
    assert len(rows) == 64
    # rank partition is in-order
    assert rows[0]["rank"] == 0 and rows[32]["rank"] == 1
    # one mini-batch per rank (32 rows), 8 micros of 4
    assert all(r["substep"] == 0 for r in rows)
    assert rows[0]["micro"] == 0 and rows[4]["micro"] == 1 and rows[31]["micro"] == 7
    # weight = 1/(world*accum*tokens_micro); micro 0 tokens:
    t0 = sum(r["resp_tokens"] for r in rows[:4])
    assert rows[0]["weight"] == pytest.approx(1.0 / (2 * 8 * t0))
    # same weight within a micro
    assert rows[1]["weight"] == rows[0]["weight"]
    # group attachment happens in _load_snapshot_rows; here check resp tokens
    assert rows[0]["resp_tokens"] > 0


@pytest.mark.skipif(not HAS_VERL, reason="verl not importable")
def test_per_token_loss_matches_verl():
    torch.manual_seed(1)
    b, L = 3, 17
    logp = torch.randn(b, L) * 0.5 - 1.0
    old = logp + torch.randn(b, L) * 0.05
    ref = logp + torch.randn(b, L) * 0.1
    adv = torch.randn(b, L)
    mask = (torch.rand(b, L) > 0.2).float()

    mine = per_token_loss(logp, old, ref, adv, mask, clip=0.2, clip_low=0.2, clip_high=0.2, clip_c=3.0, kl_coef=0.001)

    pg_loss, _, _, _ = compute_policy_loss(
        old_log_prob=old, log_prob=logp, advantages=adv, response_mask=mask,
        cliprange=0.2, cliprange_low=0.2, cliprange_high=0.2, clip_ratio_c=3.0,
        loss_agg_mode="token-mean",
    )
    kld = kl_penalty(logprob=logp, ref_logprob=ref, kl_penalty="low_var_kl")
    kl_loss = agg_loss(loss_mat=kld, loss_mask=mask, loss_agg_mode="token-mean")
    verl_total = pg_loss + 0.001 * kl_loss

    mine_total = mine.sum() / mask.sum()
    assert mine_total.item() == pytest.approx(verl_total.item(), rel=1e-6, abs=1e-8)


def test_adamw_substep_matches_torch():
    torch.manual_seed(2)
    theta0 = {"w": torch.randn(7, 5)}
    g1 = {"w": torch.randn(7, 5)}
    g2 = {"w": torch.randn(7, 5)}

    # torch reference: two substeps with weight decay
    w = torch.nn.Parameter(theta0["w"].clone().double())
    opt = torch.optim.AdamW([w], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    for g in (g1, g2):
        opt.zero_grad()
        w.grad = g["w"].clone().double()
        opt.step()

    # our reconstruction
    m = {"w": torch.zeros(7, 5, dtype=torch.float64)}
    v = {"w": torch.zeros(7, 5, dtype=torch.float64)}
    theta = {"w": theta0["w"].clone().double()}
    total = {"w": torch.zeros(7, 5, dtype=torch.float64)}
    for i, g in enumerate((g1, g2)):
        upd, m, v = adamw_substep(theta, m, v, i + 1, g, lr=1e-3, weight_decay=0.01)
        theta = {"w": theta["w"] + upd["w"]}
        total = {"w": total["w"] + upd["w"]}

    assert torch.allclose(theta["w"], w.detach(), atol=1e-12)
    assert torch.allclose(total["w"], w.detach() - theta0["w"].double(), atol=1e-12)


def test_decompose_substep_additive():
    torch.manual_seed(3)
    keys = ["a", "b"]
    m = {k: torch.randn(4, 3, dtype=torch.float64) for k in keys}
    v = {k: torch.rand(4, 3, dtype=torch.float64) + 0.1 for k in keys}
    g_full = {k: torch.randn(4, 3, dtype=torch.float64) for k in keys}
    g_a = {k: torch.randn(4, 3, dtype=torch.float64) for k in keys}
    g_b = {k: g_full[k] - g_a[k] for k in keys}
    theta = {k: torch.randn(4, 3, dtype=torch.float64) for k in keys}

    terms, m_new, v_new = decompose_substep(
        m, v, 3, g_full, {"ga": g_a, "gb": g_b}, lr=2e-3, weight_decay=0.01, theta_anchor=theta
    )
    upd_ref, m_ref, v_ref = adamw_substep(theta, m, v, 3, g_full, lr=2e-3, weight_decay=0.01)
    for k in keys:
        s = sum(t[k] for t in terms.values())
        assert torch.allclose(s, upd_ref[k], atol=1e-12), k
        assert torch.allclose(m_new[k], m_ref[k], atol=1e-12)
        assert torch.allclose(v_new[k], v_ref[k], atol=1e-12)
    assert set(terms) == {"ga", "gb", "momentum_carryover", "weight_decay"}
