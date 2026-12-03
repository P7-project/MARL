"""Periodic checkpoint settings shared by the training loops."""

from argparse import Namespace

DEFAULT_CHECKPOINT_EVERY: int = 10_000


def checkpoint_interval(args: Namespace) -> int:
    """The number of steps between checkpoints, validated."""
    interval: int = getattr(args, "checkpoint_every", DEFAULT_CHECKPOINT_EVERY)
    if interval <= 0:
        raise ValueError("--checkpoint-every must be positive")
    return interval


def checkpoint_due(step: int, total_steps: int, interval: int) -> bool:
    """Whether the step just finished should write a periodic checkpoint."""
    return step % interval == 0 and step < total_steps
