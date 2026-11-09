"""EXP-006 D2: exact-update replay for one optimizer step (closure test).

Replays one global step of the instrumented exp006_d2probe run offline:

1. Rebuilds the actor exactly as ``ActorRolloutRefWorker`` does (same model
   init, monkey patches, FSDP wrap, AdamW + LR schedule), using the run's
   resolved hydra config.
2. Loads the anchor checkpoint (model + optimizer + extra) through verl's own
   ``FSDPCheckpointManager`` so sharded state is restored by the same code
   that wrote it.
3. Rebuilds the post-advantage batch from the update-snapshot dump, applies
   the same DP dispatch partitioning (``DataProto.chunk(world_size)``), and
   runs ``DataParallelPPOActor.update_policy`` — the identical training code
   path, deterministic split, no shuffle.
4. Gathers the full bf16 state dict on rank 0 and saves it for comparison
   against the actual next checkpoint.

Usage (8 GPUs):

    torchrun --nproc_per_node=8 scripts/replay_update_step.py \
      --hydra-config <run>/hydra/.hydra/config.yaml \
      --anchor <ckpt>/global_step_1/actor \
      --snapshot <snapshots>/step_000002.pt \
      --output-dir <out>

The closure metric lives in a separate step: compare --output-dir's
replayed_full_model.pt against the merged HF dir of the real next checkpoint
(see xrl_analysis or the experiment runbook).
"""

from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from tensordict import TensorDict
from torch.distributed import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.api import FullStateDictConfig, StateDictType
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from verl.protocol import DataProto
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.distributed import initialize_global_process_group
from verl.utils.fsdp_utils import get_fsdp_state_ctx, get_fsdp_wrap_policy
from verl.utils.model import update_model_config
from verl.workers.actor.dp_actor import DataParallelPPOActor

from xrl_analysis.signed_transfer import (
    GRAD_ACCUM,
    MICRO_ROWS_PER_RANK,
    MINI_ROWS_PER_RANK,
    WORLD_SIZE,
    per_token_loss,
)


def _sharding_strategy(device_mesh):
    """Same mapping as verl.workers.fsdp_workers.get_sharding_strategy."""
    if device_mesh.ndim == 1:
        return ShardingStrategy.FULL_SHARD
    if device_mesh.ndim == 2:
        return ShardingStrategy.HYBRID_SHARD
    raise NotImplementedError(f"unsupported mesh ndim={device_mesh.ndim}")


def _build_model_and_optimizer(config, device_mesh):
    """Mirror ActorRolloutRefWorker._build_model_optimizer for the actor role."""
    from verl.utils.model import get_generation_config  # noqa: F401  (parity with worker imports)
    from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

    model_cfg = config.actor_rollout_ref.model
    actor_cfg = config.actor_rollout_ref.actor

    local_path = model_cfg.path
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(local_path, trust_remote_code=trust_remote_code)

    actor_model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code)
    override_config_kwargs = {
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    override_config_kwargs.update(OmegaConf.to_container(model_cfg.get("override_config", {}), resolve=True))
    update_model_config(actor_model_config, override_config_kwargs=override_config_kwargs)

    # Mirror fsdp_workers.py: actor master weights default to fp32; only an
    # explicit actor.fsdp_config.model_dtype overrides. (bf16 is used for the
    # rollout inference engine and for the FSDP mixed-precision cast, not for
    # the actor's persistent parameters.)
    model_dtype_override = config.actor_rollout_ref.actor.fsdp_config.get("model_dtype", None)
    torch_dtype = torch.float32 if model_dtype_override is None else getattr(torch, str(model_dtype_override))
    use_remove_padding = bool(model_cfg.get("use_remove_padding", False))
    use_fused_kernels = bool(model_cfg.get("use_fused_kernels", False))
    enable_gradient_checkpointing = bool(model_cfg.get("enable_gradient_checkpointing", False))

    from verl.models.transformers.monkey_patch import apply_monkey_patch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actor_module = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=local_path,
            torch_dtype=torch_dtype,
            config=actor_model_config,
            trust_remote_code=trust_remote_code,
        )
        fused_kernel_options = model_cfg.get("fused_kernel_options", None)
        fused_kernels_backend = fused_kernel_options.get("impl_backend", None) if fused_kernel_options is not None else None
        apply_monkey_patch(
            model=actor_module,
            use_remove_padding=use_remove_padding,
            ulysses_sp_size=1,
            use_fused_kernels=use_fused_kernels,
            fused_kernels_backend=fused_kernels_backend,
        )
        actor_module.to(torch_dtype)
        if enable_gradient_checkpointing:
            actor_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    mixed_precision = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32)
    auto_wrap_policy = get_fsdp_wrap_policy(module=actor_module, config=config.actor_rollout_ref.actor.fsdp_config.get("wrap_policy", None), is_lora=False)
    sharding_strategy = _sharding_strategy(device_mesh)

    actor_module_fsdp = FSDP(
        actor_module,
        cpu_offload=None,
        use_orig_params=False,
        auto_wrap_policy=auto_wrap_policy,
        device_id=torch.cuda.current_device(),
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision,
        sync_module_states=True,
        device_mesh=device_mesh,
        forward_prefetch=bool(config.actor_rollout_ref.actor.fsdp_config.get("forward_prefetch", False)),
    )

    optim_config = actor_cfg.optim
    actor_optimizer = torch.optim.AdamW(
        actor_module_fsdp.parameters(),
        lr=optim_config.lr,
        betas=optim_config.get("betas", (0.9, 0.999)),
        weight_decay=optim_config.get("weight_decay", 1e-2),
    )
    total_steps = optim_config.get("total_training_steps", 0)
    num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
    if num_warmup_steps < 0:
        num_warmup_steps = int(total_steps * optim_config.get("lr_warmup_steps_ratio", 0.0))
    warmup_style = optim_config.get("warmup_style", "constant")
    if warmup_style == "constant":
        lr_scheduler = get_constant_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps)
    else:
        min_lr_ratio = optim_config.get("min_lr_ratio", 0.0)
        num_cycles = optim_config.get("num_cycles", 0.5)
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=actor_optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_steps,
            min_lr_ratio=min_lr_ratio,
            num_cycles=num_cycles,
        )
    return actor_module_fsdp, actor_optimizer, lr_scheduler, tokenizer, actor_cfg


def _snapshot_to_dataproto(snapshot_path: str) -> DataProto:
    payload = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    tensors = payload["tensors"]
    batch = TensorDict({k: v for k, v in tensors.items()}, batch_size=[payload["row_count"]])
    meta_info = dict(payload.get("meta_info", {}))
    # worker.update_actor expects global_token_num for MFU metrics; replay calls
    # actor.update_policy directly, but keep it populated for parity.
    if "global_token_num" not in meta_info and "attention_mask" in tensors:
        meta_info["global_token_num"] = tensors["attention_mask"].sum(dim=-1).tolist()
    return DataProto(batch=batch, non_tensor_batch=dict(payload.get("non_tensor", {})), meta_info=meta_info)


def _gather_full_grads(fsdp_model, world_size, rank):
    """Gather full fp32 gradients by original parameter name on rank 0.

    FSDP1 (use_orig_params=False) keeps gradients as per-rank shards of each
    wrapped unit's flat parameter. summon_full_params(with_grads=True) does
    not support use_orig_params=False, so we gather the flat shards and split
    them back into original parameters with the flat param's own metadata
    (_param_infos gives module+name, _numels the segment lengths).
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDPModule

    out = {}
    for mod_path, module in fsdp_model.named_modules():
        handle = getattr(module, "_handle", None)
        if not isinstance(module, FSDPModule) or handle is None:
            continue
        flat = handle.flat_param
        shard = flat.grad
        if shard is None:
            shard = torch.zeros(flat.numel(), dtype=torch.float32, device=flat.device)
        shard = shard.detach().float()
        gathered = [torch.zeros_like(shard) for _ in range(world_size)] if rank == 0 else None
        dist.gather(shard, gather_list=gathered, dst=0)
        if rank != 0:
            continue
        full = torch.cat(gathered)
        # canonical name = the wrapped module's path (with the FSDP wrapper
        # prefix stripped) + the unit-local fqn
        prefix = mod_path
        for junk in ("_fsdp_wrapped_module.",):
            prefix = prefix.replace(junk, "")
        if prefix.endswith("_fsdp_wrapped_module"):
            prefix = prefix[: -len("_fsdp_wrapped_module")].rstrip(".")
        pos = 0
        for fqn, info, numel in zip(flat._fqns, flat._param_infos, flat._numels):
            name = f"{prefix}.{fqn}" if prefix and not fqn.startswith(prefix) else fqn
            shape = getattr(info.module, info.param_name).shape
            if name in out:
                raise RuntimeError(f"duplicate grad name {name}")
            out[name] = full[pos : pos + numel].view(shape).clone().cpu()
            pos += numel
        if pos > full.numel():
            raise RuntimeError("flat grad split overran the buffer")
    return out


def _group_grads(actor, actor_module_fsdp, snapshot_payload, world_size, rank, out_dir, substeps=(0, 1), only_groups=None):
    """Per-(substep, source-group) gradients via the faithful training path.

    CRITICAL: substep k>0's gradient is evaluated at the weights AFTER substep
    k-1's update (GRPO mini-batch updates are sequential). We therefore chain:
    after computing substep k's group gradients, we apply the real substep
    update (update_policy on that mini-batch, one optimizer step) before
    computing substep k+1. Verifying against gradients captured inside the real
    update_policy: ss0 pearson 0.999998 (jitter), ss1 at wrong anchor 0.989.
    """
    """Per-(substep, source-group) gradients via the faithful training path.

    Replicates update_policy's micro-batch loop (same _forward_micro_batch,
    same order) but (a) replaces the loss with per-token PG+KL masked to the
    target group with the ORIGINAL micro-batch token-mean denominators, and
    (b) never steps the optimizer. Gradients are reduce-scattered by FSDP as
    in training (averaged across ranks); the full fp32 gradient per group is
    gathered with summon_full_params(with_grads=True) on rank 0.

    sum_g G_g == G_all holds up to GPU reduction jitter because masking is
    additive per row.
    """
    rows = compute_row_weights_from_payload(snapshot_payload)
    if only_groups is None:
        groups = [None] + sorted({r["group"] for r in rows})
    else:
        groups = [None if g == "all" else g for g in only_groups]
    per_rank = len(rows) // world_size
    local = rows[rank * per_rank : (rank + 1) * per_rank]

    tensors = snapshot_payload["tensors"]
    temperature = float(snapshot_payload.get("meta_info", {}).get("temperature", 1.0))
    micro_denoms = {}
    for r in rows:
        key = (r["rank"], r["substep"], r["micro"])
        micro_denoms[key] = micro_denoms.get(key, 0) + r["resp_tokens"]

    for si, substep in enumerate(substeps):
        mini_rows = [r for r in local if r["substep"] == substep]
        for group in groups:
            tag = group or "all"
            for micro_start in range(0, len(mini_rows), MICRO_ROWS_PER_RANK):
                micro = mini_rows[micro_start : micro_start + MICRO_ROWS_PER_RANK]
                idx = torch.tensor([r["row_index"] for r in micro], dtype=torch.long)
                data = {k: tensors[k][idx] for k in ("responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages", "ref_log_prob") if k in tensors}
                resp_len = data["responses"].shape[1]
                data["response_mask"] = data["attention_mask"][:, -resp_len:].clone()
                micro_batch = TensorDict(data, batch_size=[len(micro)]).to(torch.cuda.current_device())

                _entropy, log_prob = actor._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=False)
                mask = micro_batch["response_mask"].float()
                loss_mat = per_token_loss(
                    log_prob, micro_batch["old_log_probs"].float(), micro_batch["ref_log_prob"].float(),
                    micro_batch["advantages"].float(), mask,
                )
                # frozen denominator: the original micro-batch token count
                denom = micro_denoms[(micro[0]["rank"], micro[0]["substep"], micro[0]["micro"])]
                if group is not None:
                    gmask = torch.tensor([1.0 if r["group"] == group else 0.0 for r in micro], device=mask.device).unsqueeze(-1)
                    loss_mat = loss_mat * gmask
                loss = loss_mat.sum() / (denom * GRAD_ACCUM)
                loss.backward()

            if rank == 0:
                print(f"substep={substep} group={tag}: gathering full grads", flush=True)
            grads = _gather_full_grads(actor_module_fsdp, world_size, rank)
            if rank == 0:
                os.makedirs(out_dir, exist_ok=True)
                torch.save(grads, os.path.join(out_dir, f"grads_ss{substep}_{tag}.pt"))
                print(f"saved grads_ss{substep}_{tag}.pt ({len(grads)} tensors)", flush=True)
            actor_module_fsdp.zero_grad(set_to_none=True)

        # chain the anchor: apply the real substep update before computing the
        # next substep's gradients (the second mini-batch in training sees the
        # post-first-substep weights)
        if si + 1 < len(substeps):
            idx = torch.tensor([r["row_index"] for r in mini_rows], dtype=torch.long)
            data = {k: tensors[k][idx] for k in ("responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages", "ref_log_prob") if k in tensors}
            mini_batch = TensorDict(data, batch_size=[len(mini_rows)])
            from verl.protocol import DataProto as _DP

            step_data = _DP(
                batch=mini_batch,
                non_tensor_batch={},
                meta_info={"temperature": temperature, "multi_turn": False},
            )
            actor.update_policy(data=step_data)
            if rank == 0:
                print(f"chained: applied real substep {substep} update", flush=True)
    dist.barrier()


def compute_row_weights_from_payload(payload):
    """Same layout math as xrl_analysis.signed_transfer.compute_row_weights,
    but from an in-memory payload (keeps GPU driver import-light at module load)."""
    tensors = payload["tensors"]
    resp_tokens = tensors["response_mask"].sum(dim=-1).cpu().numpy()
    n = len(resp_tokens)
    rows = []
    per_rank = n // WORLD_SIZE
    for idx in range(n):
        rows.append(
            dict(
                row_index=idx,
                rank=idx // per_rank,
                substep=(idx % per_rank) // MINI_ROWS_PER_RANK,
                micro=((idx % per_rank) % MINI_ROWS_PER_RANK) // MICRO_ROWS_PER_RANK,
                resp_tokens=int(resp_tokens[idx]),
            )
        )
    groups = payload["non_tensor"]["difficulty_layer"]
    for r, g in zip(rows, groups):
        r["group"] = str(g)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hydra-config", required=True, help="resolved .hydra/config.yaml of the training run")
    parser.add_argument("--anchor", required=True, help="anchor checkpoint actor dir (global_step_N/actor)")
    parser.add_argument("--snapshot", default=None, help="update snapshot step_{N+1}.pt (omit with --dump-only)")
    parser.add_argument("--dump-only", action="store_true", help="only load anchor and dump the full-precision state dict")
    parser.add_argument("--dump-optim", action="store_true", help="also dump the full AdamW optimizer state (m, v, step) and current lr")
    parser.add_argument("--group-grads", default=None, metavar="OUT_DIR",
                        help="compute per-(substep, source-group) gradients through the faithful training path "
                             "(no optimizer step); needs --snapshot; combine with --skip-checkpoint-load to anchor at the base model")
    parser.add_argument("--skip-checkpoint-load", action="store_true",
                        help="keep the freshly initialized model (anchor = training base model)")
    parser.add_argument("--substeps", default="0,1", help="comma list of substeps to compute (group-grads mode)")
    parser.add_argument("--groups", default=None, help="comma list of source groups (default: all present + 'all')")
    parser.add_argument("--capture-substep-grads", default=None, metavar="OUT_DIR",
                        help="during a normal replay, capture the full-batch gradient before each optimizer step "
                             "(diagnostic: compares update_policy's true gradients with --group-grads output)")
    parser.add_argument("--anchor-weights-pt", default=None,
                        help="load full fp32 weights from this .pt (e.g. a CPU-reconstructed mid-step anchor) "
                             "instead of a sharded checkpoint")
    parser.add_argument("--output-dir", default=None, help="output dir for replay/dump artifacts (not needed for --group-grads)")
    args = parser.parse_args()

    local_rank, rank, world_size = initialize_global_process_group()
    # Must match the training worker's mesh exactly (name included): sharded
    # checkpoint tensors store the original mesh, and FSDP load asserts
    # mesh identity (root-mesh equality) during deshard.
    device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=("fsdp",))

    config = OmegaConf.load(args.hydra_config)

    actor_module_fsdp, actor_optimizer, lr_scheduler, tokenizer, actor_cfg = _build_model_and_optimizer(config, device_mesh)

    if args.skip_checkpoint_load:
        if rank == 0:
            print("skip-checkpoint-load: anchor = freshly initialized base model")
    elif args.anchor_weights_pt:
        full = torch.load(args.anchor_weights_pt, map_location="cpu", weights_only=False)
        with get_fsdp_state_ctx(
            actor_module_fsdp, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=False), None
        ):
            actor_module_fsdp.load_state_dict(full)
        if rank == 0:
            print(f"loaded anchor weights from {args.anchor_weights_pt}")
    else:
        checkpoint_manager = FSDPCheckpointManager(
            model=actor_module_fsdp,
            optimizer=actor_optimizer,
            lr_scheduler=lr_scheduler,
            processing_class=tokenizer,
            checkpoint_config=config.actor_rollout_ref.actor.checkpoint,
        )
        checkpoint_manager.load_checkpoint(local_path=args.anchor, hdfs_path=None, del_local_after_load=False)
        if rank == 0:
            print(f"loaded anchor checkpoint from {args.anchor}")

    scalar_metrics = {}
    if args.group_grads:
        if not args.snapshot:
            raise ValueError("--group-grads requires --snapshot")
        actor_cfg = OmegaConf.create(OmegaConf.to_container(actor_cfg, resolve=True))
        actor = DataParallelPPOActor(config=actor_cfg, actor_module=actor_module_fsdp, actor_optimizer=actor_optimizer)
        snapshot_payload = torch.load(args.snapshot, map_location="cpu", weights_only=False)
        substeps = tuple(int(s) for s in args.substeps.split(","))
        only_groups = args.groups.split(",") if args.groups else None
        _group_grads(actor, actor_module_fsdp, snapshot_payload, world_size, rank, args.group_grads,
                     substeps=substeps, only_groups=only_groups)
        if rank == 0:
            print("group-grads done")
        dist.barrier()
        return

    if args.output_dir is None:
        raise ValueError("--output-dir is required for replay/dump modes")

    if args.dump_optim:
        if rank == 0:
            print("gathering full optimizer state on rank 0 (this can take a while)...")
        full_optim = FSDP.full_optim_state_dict(actor_module_fsdp, actor_optimizer, rank0_only=True)
        if rank == 0:
            os.makedirs(args.output_dir, exist_ok=True)
            state = full_optim.get("state", {})
            m = {name: s["exp_avg"] for name, s in state.items() if "exp_avg" in s}
            v = {name: s["exp_avg_sq"] for name, s in state.items() if "exp_avg_sq" in s}
            step = {name: float(s["step"]) for name, s in state.items() if "step" in s}
            payload = {
                "exp_avg": m,
                "exp_avg_sq": v,
                "step": step,
                "param_groups": full_optim.get("param_groups", []),
                "lr_last": lr_scheduler.get_last_lr()[0],
                "scheduler_state": lr_scheduler.state_dict(),
            }
            out = os.path.join(args.output_dir, "optim_state_full.pt")
            torch.save(payload, out)
            print(f"saved full optimizer state -> {out} ({len(m)} tensors)")
        dist.barrier()

    if not args.dump_only:
        if not args.snapshot and not args.dump_optim:
            raise ValueError("--snapshot is required unless --dump-only or --dump-optim")
    if args.snapshot:
        data = _snapshot_to_dataproto(args.snapshot)
        # DP_COMPUTE_PROTO dispatch: DataProto.chunk(world_size), in-order.
        local_data = data.chunk(chunks=world_size)[rank]

        # Same runtime normalization as ActorRolloutRefWorker.__init__.
        actor_cfg = OmegaConf.create(OmegaConf.to_container(actor_cfg, resolve=True))
        actor_cfg.ppo_mini_batch_size = int(actor_cfg.ppo_mini_batch_size) * int(config.actor_rollout_ref.rollout.n)
        actor_cfg.ppo_mini_batch_size //= device_mesh.size()

        actor = DataParallelPPOActor(config=actor_cfg, actor_module=actor_module_fsdp, actor_optimizer=actor_optimizer)
        if args.capture_substep_grads:
            captured = {"step_idx": 0}
            orig_step = actor_optimizer.step

            def capturing_step(*a, **kw):
                grads = _gather_full_grads(actor_module_fsdp, world_size, rank)
                if rank == 0:
                    os.makedirs(args.capture_substep_grads, exist_ok=True)
                    torch.save(grads, os.path.join(args.capture_substep_grads, f"true_grad_substep{captured['step_idx']}.pt"))
                    print(f"captured true substep gradient {captured['step_idx']} ({len(grads)} tensors)", flush=True)
                dist.barrier()
                captured["step_idx"] += 1
                return orig_step(*a, **kw)

            actor_optimizer.step = capturing_step
        metrics = actor.update_policy(data=local_data)
        lr_scheduler.step()  # mirror worker.update_actor bookkeeping; does not affect the update already done

        def _metric_mean(v):
            vals = v if isinstance(v, (list, tuple)) else [v]
            flat = []
            for x in vals:
                if isinstance(x, torch.Tensor):
                    flat.append(float(x.detach().float().mean().cpu()))
                elif np.isscalar(x):
                    flat.append(float(x))
            return float(np.mean(flat)) if flat else None

        scalar_metrics = {k: m for k, v in metrics.items() if (m := _metric_mean(v)) is not None}
        if rank == 0:
            print("update metrics:", json.dumps(scalar_metrics, indent=2))

    need_model_dump = args.dump_only or bool(args.snapshot)
    if need_model_dump:
        state_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with get_fsdp_state_ctx(actor_module_fsdp, StateDictType.FULL_STATE_DICT, state_cfg, None):
            full_state = actor_module_fsdp.state_dict()
        if rank == 0:
            os.makedirs(args.output_dir, exist_ok=True)
            out_name = "anchor_full_model.pt" if args.dump_only else "replayed_full_model.pt"
            out = os.path.join(args.output_dir, out_name)
            torch.save({k: v.cpu() for k, v in full_state.items()}, out)
            meta = {
                "anchor": args.anchor,
                "snapshot": args.snapshot,
                "world_size": world_size,
                "update_metrics": scalar_metrics,
            }
            with open(os.path.join(args.output_dir, "replay_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            print(f"saved full model -> {out}")
    dist.barrier()


if __name__ == "__main__":
    import warnings

    main()
