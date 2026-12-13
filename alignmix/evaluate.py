"""Evaluate a saved run on original, masked or external slides."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .data import load_bag, partitions, read_manifest
from .train import evaluate, model


def mask_indices(x, fraction, teacher=None, generator=None):
    count = int(len(x) * fraction)
    if teacher is None:
        drop = torch.randperm(len(x), generator=generator)[:count].to(x.device)
    else:
        drop = teacher(x)[1].topk(count).indices
    keep = torch.ones(len(x), device=x.device, dtype=torch.bool)
    keep[drop] = False
    return keep


@torch.no_grad()
def run(args):
    cfg = argparse.Namespace(**json.loads((args.run / "config.json").read_text(encoding="utf-8")))
    cfg.device = args.device
    multi = cfg.task.endswith("-mutations")
    external = args.external is not None
    if not 0 <= args.mask < 1:
        raise ValueError("Use a mask fraction in [0, 1)")
    if external and (cfg.task not in ("cptac", "nsclc") or args.mask):
        raise ValueError("External evaluation is for unmasked lung subtypes")
    source_path = args.manifest or Path(cfg.manifest)
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != cfg.manifest_sha256:
        raise ValueError("Source manifest differs from training")
    source = read_manifest(source_path, cfg.task)
    if external:
        task = "cptac" if cfg.task == "nsclc" else "nsclc"
        rows = [r for r in read_manifest(args.external, task, split=False) if r.target[0] < 2]
        if not args.features or {r.target[0] for r in rows} != {0, 1}:
            raise ValueError("Provide --features and both tumor subtypes for the external cohort")
        if ({r.patient for r in source} & {r.patient for r in rows} or
                {r.slide for r in source} & {r.slide for r in rows}):
            raise ValueError("Overlapping source and target identifiers")
    else:
        rows = partitions(source, cfg.task)["test"]
    nets = {}
    for arm in (["vanilla"] if cfg.vanilla_only else ["vanilla", "alignmix"]):
        path = args.run / arm / (args.checkpoint + ".pt")
        net = model(cfg)
        net.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
        nets[arm] = net.eval()
    result = {}
    for arm, net in nets.items():
        # Reset each arm to obtain the same random mask for each slide.
        generator = torch.Generator().manual_seed(cfg.seed)

        def get(row):
            x = load_bag(args.features or cfg.features, row, args.device, cfg.dim)
            if args.mask:
                teacher = nets["vanilla"] if args.mask_type == "attention" else None
                x = x[mask_indices(x, args.mask, teacher, generator)]
            return x

        result[arm] = evaluate(net if not external else BinaryHead(net), rows, get, multi)
    return result


class BinaryHead(torch.nn.Module):
    """Two-way softmax over LUAD and LUSC is equivalent to renormalization."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return (self.net(x)[0][:2],)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="One split directory")
    p.add_argument("--checkpoint", choices=["best", "last"], default="best")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--manifest", type=Path, help="Relocated source split CSV")
    p.add_argument("--features", type=Path, help="Relocated source features or external features")
    p.add_argument("--external", type=Path, help="Other lung cohort CSV without a split column")
    p.add_argument("--mask", type=float, default=0.0)
    p.add_argument("--mask-type", choices=["random", "attention"], default="random")
    return p


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args()), indent=2))
