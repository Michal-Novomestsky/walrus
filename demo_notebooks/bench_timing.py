#!/usr/bin/env python3
"""Benchmark a frozen Walrus forward pass on synthetic Well-style data."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from the_well.data.datasets import WellMetadata

from walrus.data.well_to_multi_transformer import ChannelsFirstWithTimeFormatter

DEFAULT_FIELD_NAMES = ("pressure", "velocity_x")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=script_dir / "checkpoints",
        help="Directory containing walrus.pt",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=script_dir / "configs",
        help="Directory containing extended_config.yaml",
    )
    parser.add_argument("--resolution", type=int, default=32, help="H and W of the grid")
    parser.add_argument("--t-in", type=int, default=2, help="Input timesteps")
    parser.add_argument("--t-out", type=int, default=1, help="Output timesteps")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup forward passes")
    parser.add_argument("--n-runs", type=int, default=10, help="Timed forward passes")
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (default: cuda if available else cpu)",
    )
    return parser.parse_args()


def load_model(checkpoint_dir: Path, config_dir: Path, device: torch.device):
    checkpoint_path = checkpoint_dir / "walrus.pt"
    config_path = config_dir / "extended_config.yaml"

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )["app"]["model"]
    config = OmegaConf.load(config_path)

    field_to_index_map = config.data.field_index_map_override
    total_input_fields = max(field_to_index_map.values()) + 1

    model = instantiate(config.model, n_states=total_input_fields)
    model.load_state_dict(checkpoint)
    model.to(device).eval()

    formatter = ChannelsFirstWithTimeFormatter()
    revin = instantiate(config.trainer.revin)()
    return model, formatter, revin, field_to_index_map


def build_batch(
    *,
    device: torch.device,
    resolution: int,
    t_in: int,
    t_out: int,
    field_indices: list[int],
) -> dict:
    n_fields = len(field_indices)
    return {
        "input_fields": torch.randn(1, t_in, resolution, resolution, 1, n_fields, device=device),
        "output_fields": torch.randn(1, t_out, resolution, resolution, 1, n_fields, device=device),
        "boundary_conditions": torch.tensor([[[2, 2], [2, 2], [2, 2]]], device=device),
        "padded_field_mask": torch.tensor([True] * n_fields, device=device),
        "field_indices": torch.tensor(field_indices, device=device),
        "metadata": WellMetadata(
            dataset_name="timing_synthetic",
            n_spatial_dims=2,
            spatial_resolution=(resolution, resolution, 1),
            field_names={0: ["pressure"], 1: ["velocity_x"], 2: []},
            scalar_names=[],
            constant_field_names={0: [], 1: [], 2: []},
            constant_scalar_names=[],
            boundary_condition_types=[],
            n_files=[],
            n_trajectories_per_file=[],
            n_steps_per_trajectory=[],
        ),
    }


def benchmark_forward(
    model,
    formatter,
    revin,
    batch: dict,
    *,
    warmup: int,
    n_runs: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    with torch.no_grad():
        inputs, _ = formatter.process_input(
            batch,
            causal_in_time=model.causal_in_time,
            predict_delta=True,
            train=False,
        )
        x, field_indices, bcs = inputs

        stats = revin.compute_stats(x, batch["metadata"])
        x_norm = revin.normalize_stdmean(x, stats)

        for _ in range(warmup):
            y_pred = model(x_norm, field_indices, bcs, metadata=batch["metadata"])
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_runs):
            y_pred = model(x_norm, field_indices, bcs, metadata=batch["metadata"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) / n_runs * 1000

    return y_pred, elapsed_ms


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.config_dir.mkdir(parents=True, exist_ok=True)

    model, formatter, revin, field_to_index_map = load_model(
        args.checkpoint_dir, args.config_dir, device
    )
    field_indices = [field_to_index_map[name] for name in DEFAULT_FIELD_NAMES]

    print(f"device: {device}")
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")

    batch = build_batch(
        device=device,
        resolution=args.resolution,
        t_in=args.t_in,
        t_out=args.t_out,
        field_indices=field_indices,
    )
    print("input_fields:", tuple(batch["input_fields"].shape), "  # B T H W D C")
    print("output_fields:", tuple(batch["output_fields"].shape))
    print("field_indices:", field_indices)

    y_pred, elapsed_ms = benchmark_forward(
        model,
        formatter,
        revin,
        batch,
        warmup=args.warmup,
        n_runs=args.n_runs,
        device=device,
    )

    x_shape = batch["input_fields"].shape
    print("model input timesteps:", x_shape[1])
    print("model output:", tuple(y_pred.shape))
    print(f"forward pass: {elapsed_ms:.2f} ms ({args.n_runs} runs averaged)")


if __name__ == "__main__":
    main()
