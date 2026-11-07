# Model Size and Inference Benchmark

The supervised CNN, DQN, and Double DQN use the same neural architecture. DQN and Double DQN differ in their temporal-difference target calculations, not in the deployed network structure.

## Architecture Size

- Trainable parameters: 6,434,928.
- Float32 parameter storage: 24.55 MiB.
- Supervised training checkpoint: 73.65 MiB.
- DQN and Double DQN training checkpoints: 98.20 MiB.

Checkpoint files are larger than the deployed parameter tensor because they preserve training state such as optimizer values; the RL checkpoints also preserve the target-network state. Their file sizes should not be interpreted as different deployed network capacities.

## Forward-Pass Benchmark

The local CUDA benchmark measured neural forward propagation only:

- Batch size 1: mean 0.306 ms per position, approximately 3,264 positions per second.
- Batch size 64: mean 0.444 ms per batch, or 0.0069 ms per position and approximately 144,270 positions per second.

These figures are hardware-specific and exclude FEN parsing, tensor construction, legal-move generation, and legal-action masking. They characterize only the shared CNN forward pass and should not be presented as complete end-to-end application latency.

The machine-readable result records the PyTorch/CUDA versions and exact device name.
