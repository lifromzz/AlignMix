"""Manifest validation and feature loading. Keep patient identifiers as strings."""
import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

TASKS = {
    "nsclc": ("LUAD", "LUSC"),
    "cptac": ("LUAD", "LUSC", "Normal"),
    "rcc": ("KIRC", "KIRP", "KICH"),
    "kirc-mutations": ("VHL", "PBRM1", "SETD2"),
    "luad-mutations": ("TP53", "KRAS", "EGFR"),
}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Slide:
    slide: str
    patient: str
    target: tuple
    split: str

    def label(self, task, device):
        y = torch.tensor(self.target, device=device)
        if task.endswith("-mutations"):
            return y.float()
        return F.one_hot(y[0], len(TASKS[task])).float()


def columns(task):
    return list(TASKS[task]) if task.endswith("-mutations") else ["label"]


def read_manifest(path, task, split=True):
    keys = columns(task)
    required = ["slide_id", "patient_id"] + keys + (["split"] if split else [])
    records, slides, assignments, targets = [], set(), {}, {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        table = csv.DictReader(handle)
        if not set(required).issubset(table.fieldnames or []):
            raise ValueError(f"Required columns: {required}")
        for line, row in enumerate(table, 2):
            if not all((row[k] or "").strip() for k in required):
                raise ValueError(f"Missing value on line {line}")
            sid, pid = row["slide_id"].strip(), row["patient_id"].strip()
            group = row["split"].strip() if split else ""
            if sid.casefold() in slides or any(s in sid for s in ("/", "\\", ":")) or sid in (".", ".."):
                raise ValueError(f"Duplicate or invalid slide ID on line {line}")
            slides.add(sid.casefold())
            if split and group not in SPLITS:
                raise ValueError(f"Unknown split on line {line}")
            if assignments.setdefault(pid, group) != group:
                raise ValueError(f"Patient crosses splits on line {line}")
            target = tuple(int(row[key]) for key in keys)
            if len(keys) > 1:
                if any(t not in (0, 1) for t in target) or targets.setdefault(pid, target) != target:
                    raise ValueError(f"Invalid or inconsistent patient labels on line {line}")
            elif target[0] not in range(len(TASKS[task])):
                raise ValueError(f"Class out of range on line {line}")
            records.append(Slide(sid, pid, target, group))
    if not records:
        raise ValueError("Empty manifest")
    return records


def partitions(rows, task):
    parts = {key: [r for r in rows if r.split == key] for key in SPLITS}
    for key, part in parts.items():
        if not part:
            raise ValueError(f"Empty {key} split")
        if task.endswith("-mutations"):
            if any(len(set(y)) < 2 for y in zip(*(r.target for r in part))):
                raise ValueError(f"Need positives and negatives for every gene in {key}")
        elif len({r.target for r in part}) != len(TASKS[task]):
            raise ValueError(f"Missing class in {key}")
    return parts


def load_bag(directory, slide, device, dim=1024):
    path = Path(directory) / (slide.slide + ".pt")
    x = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(x, dict):
        if "l34" in x:
            x = x["l34"][:, :dim]
        else:
            x = x.get("l3", x.get("features"))
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.size(1) != dim or len(x) == 0:
        raise ValueError(f"{path} must contain a nonempty [N, {dim}] tensor")
    x = x.detach().float()
    if not torch.isfinite(x).all():
        raise ValueError(f"Nonfinite features in {path}")
    return x.to(device)
