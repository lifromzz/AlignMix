"""Create independent repeated patient hold-outs from a cohort CSV."""
import argparse
import csv
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from .data import TASKS, columns, partitions, read_manifest


def assign(rows, task, seed):
    multilabel = task.endswith("-mutations")
    groups = defaultdict(set)
    for row in rows:
        groups[row.target if multilabel else ()].add(row.patient)
    rng = random.Random(seed)
    assignments = {}
    # Cumulative rounding keeps global patient counts close to target, even
    # for rare label combinations. All slides from one patient move together.
    n = 0
    train, val = (0.65, 0.10) if multilabel else (0.60, 0.20)
    for key in sorted(groups, key=lambda k: (len(groups[k]), k)):
        patients = sorted(groups[key])
        rng.shuffle(patients)
        end = n + len(patients)
        n_train = round(train * end) - round(train * n)
        n_val = round(val * end) - round(val * n)
        # In very small strata a patient can only be assigned to one subset.
        n_val = min(len(patients) - n_train, n_val)
        assignments.update({p: "train" if i < n_train else "val" if i < n_train + n_val
                            else "test" for i, p in enumerate(patients)})
        n = end
    result = [replace(r, split=assignments[r.patient]) for r in rows]
    partitions(result, task)
    return result


def write_manifest(path, rows, task):
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["slide_id", "patient_id", *columns(task), "split"])
        for r in rows:
            table.writerow([r.slide, r.patient, *r.target, r.split])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = read_manifest(args.cohort, args.task, split=False)
    args.out.mkdir(exist_ok=True, parents=True)
    repeats = 5 if args.task.endswith("-mutations") else 4
    results = [assign(rows, args.task, args.seed + i) for i in range(repeats)]
    for i, result in enumerate(results):
        path = args.out / f"split_{i}.csv"
        write_manifest(path, result, args.task)
        print(path, {k: len({r.patient for r in v}) for k, v in partitions(result, args.task).items()})


if __name__ == "__main__":
    main()
