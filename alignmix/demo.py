"""Write a tiny synthetic feature dataset for an end-to-end check."""
import argparse
from pathlib import Path

import torch

from .data import Slide, TASKS
from .split import write_manifest


def create(root, task="nsclc", dim=1024):
    generator = torch.Generator().manual_seed(19)
    classes = len(TASKS[task])
    means = torch.randn(classes, dim, generator=generator) * 0.05
    rows = []
    (root / "features").mkdir(parents=True, exist_ok=False)
    for split, count in [("train", 18), ("val", 6), ("test", 6)]:
        for i in range(count):
            idx = i % classes
            target = (idx,) if not task.endswith("-mutations") else tuple(int(j == idx) for j in range(3))
            name = f"sim_{split}_{i}"
            rows.append(Slide(name, name, target, split))
            x = means[idx] + torch.randn(5 + i % 8, dim, generator=generator) * 0.1
            torch.save(x, root / "features" / (name + ".pt"))
    write_manifest(root / "split.csv", rows, task)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, default="nsclc")
    args = p.parse_args()
    create(args.out, args.task)
