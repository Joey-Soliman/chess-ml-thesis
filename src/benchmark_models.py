"""Benchmark frozen thesis model size and neural-network inference latency.

The supervised CNN, DQN, and Double DQN use the same ``ChessCNN`` architecture;
the RL algorithms differ in how targets are computed during training. This
benchmark therefore reports one architecture-level forward-pass measurement
and the on-disk sizes of every selected checkpoint. Legal-move generation and
masking are intentionally excluded and documented separately from neural
inference latency.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from model import ChessCNN


OUTPUT = Path("results/summaries/model_efficiency.json")
CHECKPOINTS = {
    "supervised_cnn": [
        Path(
            "results/runs/"
            f"supervised_cnn_exclude_bullet_allplies_lr3e4_wd1e4_seed{seed}/best.pt"
        )
        for seed in (42, 7, 123)
    ],
    "dqn": [
        Path(f"results/runs/dqn_multistep_unshaped_100k_seed{seed}/best.pt")
        for seed in (42, 7, 123)
    ],
    "double_dqn": [
        Path(
            f"results/runs/double_dqn_multistep_unshaped_100k_seed{seed}/best.pt"
        )
        for seed in (42, 7, 123)
    ],
}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_batch(
    model: ChessCNN,
    device: torch.device,
    batch_size: int,
    *,
    warmup_iterations: int = 25,
    measured_iterations: int = 100,
) -> dict[str, float | int]:
    sample = torch.zeros((batch_size, 13, 8, 8), device=device)
    with torch.inference_mode():
        for _ in range(warmup_iterations):
            model(sample)
        synchronize(device)

        observations: list[float] = []
        for _ in range(measured_iterations):
            start = time.perf_counter()
            model(sample)
            synchronize(device)
            observations.append((time.perf_counter() - start) * 1000)

    return {
        "batch_size": batch_size,
        "iterations": measured_iterations,
        "mean_batch_ms": statistics.mean(observations),
        "median_batch_ms": statistics.median(observations),
        "mean_ms_per_position": statistics.mean(observations) / batch_size,
        "positions_per_second": batch_size
        / (statistics.mean(observations) / 1000),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        CHECKPOINTS["supervised_cnn"][0], map_location=device, weights_only=False
    )
    model = ChessCNN(num_moves=4208).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    result = {
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "architecture": "ChessCNN shared by supervised CNN, DQN, and Double DQN",
        "trainable_parameters": trainable_parameters,
        "parameter_storage_bytes_float32": parameter_bytes,
        "parameter_storage_mib_float32": parameter_bytes / (1024**2),
        "checkpoint_sizes": {
            approach: {
                "bytes_by_seed": [path.stat().st_size for path in paths],
                "mean_mib": statistics.mean(path.stat().st_size for path in paths)
                / (1024**2),
            }
            for approach, paths in CHECKPOINTS.items()
        },
        "forward_pass_only": {
            str(batch_size): benchmark_batch(model, device, batch_size)
            for batch_size in (1, 64)
        },
        "scope_note": (
            "Forward pass excludes FEN parsing, tensor construction, legal-move "
            "generation, and action masking. Results are hardware-specific."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved model benchmark to {OUTPUT}")


if __name__ == "__main__":
    main()
