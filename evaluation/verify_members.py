"""Verify paper benchmark inputs, refits and predictions."""
from pathlib import Path

if __package__:
    from .data.benchmark.verify_members import verify
else:
    from data.benchmark.verify_members import verify


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent / "data/benchmark")
