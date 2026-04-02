from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from sae.loader import load_tensor_bundle

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None


@dataclass
class TrainConfig:
    batch_size: int = 256
    epochs: int = 4
    learning_rate: float = 1e-3
    l1_coef: float = 1e-3
    val_split: float = 0.1
    seed: int = 0
    max_samples: int = 50000
    hidden_dim: int = 0
    expansion_factor: float = 4.0
    hidden_dim_cap: int = 8192


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sae-train",
        description="Train a minimal sparse autoencoder from extracted activation tensors.",
    )
    parser.add_argument(
        "--activations",
        type=str,
        required=True,
        help="Path to an activation bundle produced by `python -m sae.extract_activations`.",
    )
    parser.add_argument(
        "--layer",
        type=str,
        default="auto",
        help='Activation tensor selector. Use "auto" for the middle layer, or provide a substring match.',
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=4, help="Number of epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="AdamW learning rate.")
    parser.add_argument("--l1-coef", type=float, default=1e-3, help="L1 sparsity coefficient.")
    parser.add_argument("--val-split", type=float, default=0.1, help="Fraction of samples used for validation.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50000,
        help="Max activation rows for training. Use 0 for no subsampling (all rows in tensor).",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=0,
        help="SAE latent width. Use 0 to auto-scale from the input width.",
    )
    parser.add_argument(
        "--expansion-factor",
        type=float,
        default=4.0,
        help="When --hidden-dim is 0: hidden_dim ≈ input_dim * this factor (before cap).",
    )
    parser.add_argument(
        "--hidden-dim-cap",
        type=int,
        default=8192,
        help="Upper bound for auto hidden_dim. Use 0 for no cap (can be very large).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output checkpoint path. If empty, save under checkpoints/<model>/sae/train/.",
    )
    parser.add_argument(
        "--tensorboard-dir",
        type=str,
        default="",
        help="TensorBoard log directory. If empty, defaults under checkpoints/<model>/sae/tensorboard/.",
    )
    parser.add_argument("--log-every", type=int, default=1, help="Write TensorBoard scalars every N epochs.")
    return parser.parse_args()


def _safe_int(value: object | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _extract_layer_index(name: str) -> int | None:
    match = re.search(r"layer_(\d+)", name)
    if match:
        return int(match.group(1))
    return None


def _select_activation_key(tensors: dict[str, torch.Tensor], selector: str) -> str:
    if not tensors:
        raise ValueError("No activation tensors were found.")
    keys = sorted(tensors)
    if selector.strip().lower() == "auto":
        layer_keys = []
        for key in keys:
            idx = _extract_layer_index(key)
            if idx is not None:
                layer_keys.append((idx, key))
        if layer_keys:
            layer_keys.sort()
            return layer_keys[len(layer_keys) // 2][1]
        return keys[len(keys) // 2]
    matches = [key for key in keys if selector in key]
    if not matches:
        raise KeyError(f"No activation tensor matched selector `{selector}`.")
    if len(matches) == 1:
        return matches[0]
    layer_keys = []
    for key in matches:
        idx = _extract_layer_index(key)
        if idx is not None:
            layer_keys.append((idx, key))
    if layer_keys:
        layer_keys.sort()
        return layer_keys[len(layer_keys) // 2][1]
    return matches[len(matches) // 2]


def _default_output_path(activations_path: Path, selected_key: str) -> Path:
    meta_model_root = None
    try:
        tensors, metadata = load_tensor_bundle(activations_path)
        del tensors
        if metadata and isinstance(metadata.get("checkpoint"), str):
            meta_model_root = Path(metadata["checkpoint"]).expanduser().resolve().parent
    except Exception:
        meta_model_root = None
    model_root = meta_model_root or activations_path.parent
    layer_tag = selected_key.split(":")[-1].replace(".", "_")
    return model_root / "sae" / "train" / f"sae_{layer_tag}.pt"


class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)
        self.activation = nn.ReLU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.encoder.weight, a=math.sqrt(5))
        nn.init.zeros_(self.encoder.bias)
        nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5))
        nn.init.zeros_(self.decoder.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.activation(self.encoder(x))
        recon = self.decoder(hidden)
        return recon, hidden


def _normalize(train: torch.Tensor, val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = train.mean(dim=0, keepdim=True)
    std = train.std(dim=0, keepdim=True).clamp_min(1e-6)
    return (train - mean) / std, (val - mean) / std, mean, std


def _batch_indices(num_rows: int, batch_size: int, generator: torch.Generator) -> list[torch.Tensor]:
    perm = torch.randperm(num_rows, generator=generator)
    return list(perm.split(batch_size))


def _prepare_activation_matrix(
    tensors: dict[str, torch.Tensor],
    selector: str,
    max_samples: int,
    seed: int,
) -> tuple[str, torch.Tensor]:
    selected_key = _select_activation_key(tensors, selector)
    matrix = tensors[selected_key].detach().cpu().float()
    if matrix.ndim > 2:
        matrix = matrix.reshape(-1, matrix.shape[-1])
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D activation matrix, got shape {tuple(matrix.shape)} from {selected_key}.")

    if max_samples > 0 and matrix.shape[0] > max_samples:
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(matrix.shape[0], generator=generator)[:max_samples]
        matrix = matrix.index_select(0, indices)
    return selected_key, matrix


def _save_bundle(
    output_path: Path,
    model: SparseAutoencoder,
    *,
    meta: dict[str, Any],
    mean: torch.Tensor,
    std: torch.Tensor,
    loss_history: list[dict[str, float]],
) -> None:
    payload: dict[str, Any] = {
        "meta": meta,
        "encoder.weight": model.encoder.weight.detach().cpu(),
        "encoder.bias": model.encoder.bias.detach().cpu(),
        "decoder.weight": model.decoder.weight.detach().cpu(),
        "decoder.bias": model.decoder.bias.detach().cpu(),
        "input_mean": mean.detach().cpu(),
        "input_std": std.detach().cpu(),
        "loss_history": loss_history,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)


def _default_tensorboard_dir(activations_path: Path, selected_key: str) -> Path:
    meta_model_root = None
    try:
        _, metadata = load_tensor_bundle(activations_path)
        if metadata and isinstance(metadata.get("checkpoint"), str):
            meta_model_root = Path(metadata["checkpoint"]).expanduser().resolve().parent
    except Exception:
        meta_model_root = None
    model_root = meta_model_root or activations_path.parent
    layer_tag = selected_key.split(":")[-1].replace(".", "_")
    return model_root / "sae" / "tensorboard" / layer_tag


def main() -> int:
    args = parse_args()
    cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l1_coef=args.l1_coef,
        val_split=args.val_split,
        seed=args.seed,
        max_samples=args.max_samples,
        hidden_dim=args.hidden_dim,
        expansion_factor=args.expansion_factor,
        hidden_dim_cap=args.hidden_dim_cap,
    )

    activations_path = Path(args.activations).expanduser().resolve()
    tensors, metadata = load_tensor_bundle(activations_path)
    selected_key, matrix = _prepare_activation_matrix(
        tensors=tensors,
        selector=args.layer,
        max_samples=cfg.max_samples,
        seed=cfg.seed,
    )
    if matrix.shape[0] < 2:
        raise ValueError("Not enough activation rows to train SAE.")

    generator = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(matrix.shape[0], generator=generator)
    matrix = matrix.index_select(0, perm)

    split_idx = max(1, int(matrix.shape[0] * (1.0 - cfg.val_split)))
    split_idx = min(split_idx, matrix.shape[0] - 1)
    train_x = matrix[:split_idx]
    val_x = matrix[split_idx:]
    train_x, val_x, mean, std = _normalize(train_x, val_x)

    input_dim = int(train_x.shape[1])
    if cfg.hidden_dim > 0:
        hidden_dim = cfg.hidden_dim
    else:
        cap = cfg.hidden_dim_cap if cfg.hidden_dim_cap > 0 else 2**30
        hidden_dim = min(max(int(input_dim * cfg.expansion_factor), 512), cap)
    model = SparseAutoencoder(input_dim=input_dim, hidden_dim=hidden_dim)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_x = train_x.to(device)
    val_x = val_x.to(device)
    mean = mean.to(device)
    std = std.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    loss_history: list[dict[str, float]] = []
    num_batches = max(1, math.ceil(train_x.shape[0] / cfg.batch_size))
    tb_dir = Path(args.tensorboard_dir).expanduser().resolve() if args.tensorboard_dir else _default_tensorboard_dir(activations_path, selected_key)
    writer = None
    if SummaryWriter is not None:
        tb_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(tb_dir))
    else:
        print("[sae-train] tensorboard package not available; skipping TensorBoard logs")

    print(f"[sae-train] activations: {activations_path}")
    print(f"[sae-train] selected tensor: {selected_key}")
    print(f"[sae-train] train rows: {train_x.shape[0]}, val rows: {val_x.shape[0]}, width: {input_dim}, hidden: {hidden_dim}")
    print(f"[sae-train] device: {device}")
    print(f"[sae-train] tensorboard dir: {tb_dir}")

    if writer is not None:
        writer.add_text(
            "run/config",
            "\n".join(
                [
                    f"activations: {activations_path}",
                    f"selected_tensor: {selected_key}",
                    f"input_dim: {input_dim}",
                    f"hidden_dim: {hidden_dim}",
                    f"batch_size: {cfg.batch_size}",
                    f"epochs: {cfg.epochs}",
                    f"learning_rate: {cfg.learning_rate}",
                    f"l1_coef: {cfg.l1_coef}",
                    f"val_split: {cfg.val_split}",
                    f"seed: {cfg.seed}",
                    f"max_samples: {cfg.max_samples}",
                    f"expansion_factor: {cfg.expansion_factor}",
                    f"hidden_dim_cap: {cfg.hidden_dim_cap}",
                ]
            ),
        )

    try:
        for epoch in range(cfg.epochs):
            model.train()
            epoch_loss = 0.0
            epoch_recon = 0.0
            epoch_l1 = 0.0
            batch_count = 0
            for batch_ids in _batch_indices(train_x.shape[0], cfg.batch_size, generator):
                batch = train_x[batch_ids]
                recon, hidden = model(batch)
                recon_loss = torch.mean((recon - batch) ** 2)
                l1_loss = hidden.abs().mean()
                loss = recon_loss + cfg.l1_coef * l1_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.detach().item())
                epoch_recon += float(recon_loss.detach().item())
                epoch_l1 += float(l1_loss.detach().item())
                batch_count += 1

            model.eval()
            with torch.no_grad():
                val_recon, val_hidden = model(val_x)
                val_recon_loss = torch.mean((val_recon - val_x) ** 2).item()
                val_l1 = val_hidden.abs().mean().item()
                val_sparsity = (val_hidden <= 0).float().mean().item()
                val_hidden_mean = val_hidden.mean().item()
                val_hidden_std = val_hidden.std().item()

            avg_loss = epoch_loss / max(1, batch_count)
            avg_recon = epoch_recon / max(1, batch_count)
            avg_l1 = epoch_l1 / max(1, batch_count)
            loss_history.append(
                {
                    "epoch": float(epoch + 1),
                    "train_loss": avg_loss,
                    "train_recon_loss": avg_recon,
                    "train_l1": avg_l1,
                    "val_recon_loss": float(val_recon_loss),
                    "val_l1": float(val_l1),
                    "val_sparsity": float(val_sparsity),
                }
            )
            print(
                f"[sae-train] epoch {epoch + 1}/{cfg.epochs} "
                f"train_loss={avg_loss:.6f} train_recon={avg_recon:.6f} "
                f"train_l1={avg_l1:.6f} val_recon={val_recon_loss:.6f} val_sparsity={val_sparsity:.4f}"
            )

            if writer is not None and (epoch % max(1, args.log_every) == 0):
                step = epoch + 1
                writer.add_scalar("loss/train_total", avg_loss, step)
                writer.add_scalar("loss/train_recon", avg_recon, step)
                writer.add_scalar("loss/train_l1", avg_l1, step)
                writer.add_scalar("loss/val_recon", val_recon_loss, step)
                writer.add_scalar("loss/val_l1", val_l1, step)
                writer.add_scalar("sparsity/val_fraction_zero", val_sparsity, step)
                writer.add_scalar("hidden/val_mean", val_hidden_mean, step)
                writer.add_scalar("hidden/val_std", val_hidden_std, step)
                writer.add_histogram("weights/encoder_weight", model.encoder.weight.detach().cpu(), step)
                writer.add_histogram("weights/decoder_weight", model.decoder.weight.detach().cpu(), step)
                writer.add_histogram("activations/val_hidden", val_hidden.detach().cpu(), step)
                writer.add_histogram("activations/val_reconstruction", val_recon.detach().cpu(), step)
    finally:
        if writer is not None:
            writer.flush()
            writer.close()

    output_path = Path(args.output).expanduser().resolve() if args.output else _default_output_path(activations_path, selected_key)
    meta = {
        "activations": str(activations_path),
        "selected_tensor": selected_key,
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "batch_size": cfg.batch_size,
        "epochs": cfg.epochs,
        "learning_rate": cfg.learning_rate,
        "l1_coef": cfg.l1_coef,
        "val_split": cfg.val_split,
        "seed": cfg.seed,
        "max_samples": cfg.max_samples,
        "expansion_factor": cfg.expansion_factor,
        "hidden_dim_cap": cfg.hidden_dim_cap,
        "source_metadata": metadata or {},
        "device": str(device),
        "tensorboard_dir": str(tb_dir),
        "loss_history": loss_history,
    }
    _save_bundle(output_path, model, meta=meta, mean=mean, std=std, loss_history=loss_history)
    print(f"[sae-train] saved: {output_path}")
    print("[sae-train] next step: run `python -m sae --checkpoint <sae.pt> --output <report.html>`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
