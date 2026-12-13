"""Train and evaluate paired Vanilla MIL and AlignMix models."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .augment import candidate_pool, mix, retrieve, summarize
from .data import TASKS, load_bag, partitions, read_manifest
from .metrics import metrics
from .models import MODELS
from .optim import Ranger


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path, help="CSV or directory of split_0.csv, ...")
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--model", choices=MODELS, default="abmil")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--pool", type=int, default=16)
    p.add_argument("--clusters", type=int, default=4)
    p.add_argument("--eps", type=float, default=0.5)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--objective", choices=["regularized", "transport"], default="regularized")
    p.add_argument("--pair", choices=["min", "max", "random"], default="min")
    p.add_argument("--constraint", choices=["any", "same", "different"], default="any")
    p.add_argument("--representation", default="attention",
                   choices=["attention", "uniform", "cosine", "mean", "embedding",
                            "centroid", "chamfer", "energy"])
    p.add_argument("--fusion", default="nna",
                   choices=["nna", "dual", "a", "b", "concat", "shuffle", "position", "farthest"])
    p.add_argument("--smoothing", type=float, default=0.0)
    p.add_argument("--fraction", type=float, default=1.0, help="Training slide fraction")
    p.add_argument("--cache", action="store_true", help="Cache bags in CPU memory")
    p.add_argument("--vanilla-only", action="store_true")
    return p


def model(args):
    return MODELS[args.model](args.dim, len(TASKS[args.task])).to(args.device)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


class Bags:
    def __init__(self, args):
        self.args, self.cache = args, {}

    def __call__(self, row):
        if row.slide not in self.cache:
            x = load_bag(self.args.features, row, "cpu", self.args.dim)
            if self.args.cache:
                self.cache[row.slide] = x
        else:
            x = self.cache[row.slide]
        return x.to(self.args.device)


@torch.no_grad()
def evaluate(net, rows, get, multilabel):
    net.eval()
    scores = []
    for r in rows:
        logits = net(get(r))[0]
        scores.append(logits.sigmoid() if multilabel else logits.softmax(0))
    return metrics(rows, torch.stack(scores).cpu().numpy(), multilabel)


def fit(args, parts, get, dest, seed, teacher=None):
    augmented = teacher is not None
    folder = dest / ("alignmix" if augmented else "vanilla")
    folder.mkdir()
    train = parts["train"]
    multi = args.task.endswith("-mutations")
    order, rng = random.Random(seed), random.Random(seed + 5000)
    bank = []
    if augmented:
        teacher.eval().requires_grad_(False)
        torch.manual_seed(seed)
        bank = [summarize(teacher, get(row), args.clusters) for row in train]
    # Fit a new student. Both arms use the same initialization and slide order.
    torch.manual_seed(seed)
    net = model(args)
    optimizer = Ranger(net.parameters(), args.lr, args.weight_decay)
    best = -float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        indices = list(range(len(train)))
        order.shuffle(indices)
        total, residuals = 0.0, []
        for i in indices:
            x = get(train[i])
            y = train[i].label(args.task, args.device)
            pairs = [(x, y)]
            if augmented:
                pool = candidate_pool(train, i, args.pool, rng, multi, args.constraint)
                j, residual = retrieve(bank, i, pool, args)
                if residual is not None:
                    residuals.append(residual)
                lam = rng.betavariate(args.alpha, args.alpha)
                pairs = mix(x, get(train[j]), y, train[j].label(args.task, args.device),
                            lam, args.fusion, args.chunk)
            optimizer.zero_grad(set_to_none=True)
            # Backpropagate one branch at a time to bound activation memory.
            scale = 0.5 if multi and len(pairs) == 3 else 1 / len(pairs)
            for features, target in pairs:
                logits = net(features)[0]
                loss = (F.binary_cross_entropy_with_logits(logits, target) if multi else
                        F.cross_entropy(logits, target, label_smoothing=args.smoothing))
                (loss * scale).backward()
                total += float(loss.detach()) * scale
            optimizer.step()
        val = evaluate(net, parts["val"], get, multi)
        score = val["ap"] if multi else (val["acc"] + val["auc"]) / 2
        entry = {"epoch": epoch, "train_loss": total / len(train), "val": val, "selection": score}
        if residuals:
            r = torch.stack(residuals)
            entry.update(ot_l1_mean=float(r.mean()), ot_l1_max=float(r.max()))
        if score > best:
            best = score
            best_entry = entry
            torch.save(net.state_dict(), folder / "best.pt")
        with (folder / "epochs.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(entry, allow_nan=False), file=log)
        print(folder.name, entry, flush=True)
    torch.save(net.state_dict(), folder / "last.pt")
    net.load_state_dict(torch.load(folder / "best.pt", map_location=args.device, weights_only=True))
    result = evaluate(net, parts["test"], get, multi)
    write_json(folder / "metrics.json", {"selected": best_entry, "test": result})
    return net, result


def run(args):
    multi = args.task.endswith("-mutations")
    if multi and (args.model == "dsmil" or args.smoothing):
        raise ValueError("Mutation runs use ABMIL or ILRA with unsmoothed BCE")
    if min(args.epochs, args.iterations, args.clusters, args.chunk, args.pool, args.dim,
           args.alpha, args.eps, args.lr) <= 0 or not 0 < args.fraction <= 1 or not 0 <= args.smoothing <= 1:
        raise ValueError("Invalid run parameters")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    files = ([args.manifest / f"split_{i}.csv" for i in range(5 if multi else 4)]
             if args.manifest.is_dir() else [args.manifest])
    results = []
    for i, path in enumerate(files):
        seed = args.seed + i
        parts = partitions(read_manifest(path, args.task), args.task)
        if args.fraction < 1:
            n = max(1, round(len(parts["train"]) * args.fraction))
            parts["train"] = random.Random(seed).sample(parts["train"], n)
            partitions(sum(parts.values(), []), args.task)
        if not args.vanilla_only and len(parts["train"]) <= args.pool:
            raise ValueError("Training set too small. Reduce --pool.")
        dest = args.out / f"split_{i}"
        dest.mkdir(parents=True, exist_ok=False)
        write_json(dest / "config.json", {**vars(args), "seed": seed, "manifest": path,
                   "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "slides": {k: len(v) for k, v in parts.items()}, "torch": torch.__version__})
        get = Bags(args)
        teacher, vanilla = fit(args, parts, get, dest, seed)
        result = {"vanilla": vanilla}
        if not args.vanilla_only:
            _, result["alignmix"] = fit(args, parts, get, dest, seed, teacher)
        results.append(result)
    summary = {}
    for arm in results[0]:
        summary[arm] = {}
        for metric in results[0][arm]:
            values = [float(r[arm][metric]) for r in results]
            summary[arm][metric] = {"values": values, "mean": float(np.mean(values)),
                                     "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parser().parse_args())
