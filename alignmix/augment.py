"""OT-guided bag retrieval and nearest-neighbor-aligned Mixup (Sections 3.3–3.5)."""
from typing import NamedTuple

import torch
from torch.nn import functional as F


class Summary(NamedTuple):
    centers: torch.Tensor
    mass: torch.Tensor
    mean: torch.Tensor
    embedding: torch.Tensor


@torch.no_grad()
def prototypes(x, attention, k=4, steps=50):
    """Lloyd iterations with ordinary centroids and attention-weighted masses.

    Empty slots remain at zero mass so short and constant bags can be batched.
    """
    if k < 1 or len(x) == 0 or attention.numel() != len(x):
        raise ValueError("Need a nonempty bag, positive K and one attention per patch")
    a = attention.flatten()
    if not torch.isfinite(a).all() or (a < 0).any() or a.sum() <= 0:
        raise ValueError("Invalid attention mass")
    centers = x[torch.randperm(len(x), device=x.device)[:k]]
    for _ in range(steps):
        labels = torch.cdist(x, centers).argmin(1)
        counts = torch.bincount(labels, minlength=len(centers))[:, None]
        sums = torch.zeros_like(centers).index_add_(0, labels, x)
        updated = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
        shift = torch.linalg.vector_norm(updated - centers)
        centers = updated
        if shift < 1e-4:
            break
    mass = a.new_zeros(k).scatter_add_(0, labels, a)
    return F.pad(centers, (0, 0, 0, k - len(centers))), mass / mass.sum()


@torch.no_grad()
def sinkhorn(cost, a, b, eps=0.5, iterations=100, objective="regularized"):
    """Batched log-space updates. Return score, transport plan and marginal error."""
    if eps <= 0 or iterations < 1:
        raise ValueError("Sinkhorn needs positive epsilon and iterations")
    if objective not in ("regularized", "transport"):
        raise ValueError(objective)
    # Zero-mass rows/columns have -inf log scaling and hence exactly zero flow.
    log_kernel = -cost / eps
    log_a, log_b = a.log(), b.log()
    v = torch.zeros_like(b)
    for _ in range(iterations):
        u = log_a - torch.logsumexp(log_kernel + v[:, None, :], dim=2)
        v = log_b - torch.logsumexp(log_kernel + u[:, :, None], dim=1)
    plan = (log_kernel + u[:, :, None] + v[:, None, :]).exp()
    score = (cost * plan).sum((1, 2))
    if objective == "regularized":
        score += eps * torch.xlogy(plan, plan).sum((1, 2))
    residual = torch.maximum((plan.sum(2) - a).abs().sum(1),
                             (plan.sum(1) - b).abs().sum(1))
    if not torch.isfinite(score).all():
        raise FloatingPointError("OT score is not finite. Check the input feature scale.")
    return score, plan, residual


@torch.no_grad()
def summarize(teacher, x, k):
    _, attention, embedding = teacher(x)
    centers, mass = prototypes(x, attention, k)
    return Summary(centers, mass, x.mean(0), embedding)


def candidate_pool(rows, i, size, rng, multilabel=False, constraint="any"):
    """Draw a fresh reference set without replacement from the training split."""
    if not multilabel and constraint == "any" and len(rows) > size:
        ids = rng.sample(range(len(rows) - 1), size)
        return [j + int(j >= i) for j in ids]
    candidates = [j for j in range(len(rows)) if j != i]
    if multilabel:
        candidates = [j for j in candidates if rows[j].patient != rows[i].patient]
    if constraint != "any":
        candidates = [j for j in candidates
                      if (rows[j].target == rows[i].target) == (constraint == "same")]
    if len(candidates) < size:
        raise ValueError(f"Only {len(candidates)} eligible partners. Reduce --pool or add training slides.")
    return rng.sample(candidates, size)


@torch.no_grad()
def retrieve(cache, i, indices, args):
    """All distance calculations use frozen embeddings, never the test set."""
    query = cache[i]
    refs = [cache[j] for j in indices]
    if args.pair == "random":
        return indices[0], None  # uniform first element of a shuffled sample
    if args.representation in ("mean", "embedding"):
        x = getattr(query, args.representation)
        y = torch.stack([getattr(ref, args.representation) for ref in refs])
        scores = 1 - F.cosine_similarity(x[None], y)
        residual = None
    else:
        centers = torch.stack([ref.centers for ref in refs])
        a = query.mass.expand(len(refs), -1)
        b = torch.stack([ref.mass for ref in refs])
        if args.representation == "centroid":
            x = query.mass @ query.centers
            y = (b[:, :, None] * centers).sum(1)
            scores = 1 - F.cosine_similarity(x[None], y)
            residual = None
        elif args.representation in ("chamfer", "energy"):
            source = query.centers.expand_as(centers)
            distance = torch.cdist(source, centers)
            if args.representation == "chamfer":
                forward = distance.masked_fill(b[:, None, :] == 0, torch.inf).amin(2)
                reverse = distance.masked_fill(a[:, :, None] == 0, torch.inf).amin(1)
                scores = ((a * forward).sum(1) + (b * reverse).sum(1)) / 2
            else:
                cross = (distance * a[:, :, None] * b[:, None, :]).sum((1, 2))
                xx = (torch.cdist(source, source) * a[:, :, None] * a[:, None, :]).sum((1, 2))
                yy = (torch.cdist(centers, centers) * b[:, :, None] * b[:, None, :]).sum((1, 2))
                scores = 2 * cross - xx - yy
            residual = None
        elif args.representation == "cosine":
            sim = F.normalize(query.centers) @ F.normalize(centers, dim=-1).transpose(1, 2)
            valid = (a[:, :, None] > 0) & (b[:, None, :] > 0)
            scores = 1 - (sim * valid).sum((1, 2)) / valid.sum((1, 2))
            residual = None
        else:
            if args.representation == "uniform":
                a = F.normalize((a > 0).float(), p=1)
                b = F.normalize((b > 0).float(), p=1)
            cost = torch.cdist(query.centers.expand_as(centers), centers).square()
            scores, _, residual = sinkhorn(cost, a, b, args.eps, args.iterations, args.objective)
    pos = int(scores.argmin() if args.pair == "min" else scores.argmax())
    return indices[pos], None if residual is None else residual[pos]


@torch.no_grad()
def neighbors(a, b, chunk=1024, farthest=False):
    """Find both assignments in a single tiled pass without storing an N x M matrix."""
    if chunk < 1:
        raise ValueError("Chunk size must be positive")
    best_a = a.new_full((len(a),), float("inf"))
    best_b = b.new_full((len(b),), float("inf"))
    ab = torch.zeros_like(best_a, dtype=torch.long)
    ba = torch.zeros_like(best_b, dtype=torch.long)
    for i in range(0, len(a), chunk):
        rows = slice(i, i + chunk)
        for j in range(0, len(b), chunk):
            cols = slice(j, j + chunk)
            d = torch.cdist(a[rows], b[cols]).square()
            if farthest:
                d.neg_()
            da, ia = d.min(1)
            db, ib = d.min(0)
            ab[rows] = torch.where(da < best_a[rows], j + ia, ab[rows])
            ba[cols] = torch.where(db < best_b[cols], i + ib, ba[cols])
            best_a[rows] = torch.minimum(best_a[rows], da)
            best_b[cols] = torch.minimum(best_b[cols], db)
    return ab, ba


@torch.no_grad()
def mix(a, b, ya, yb, lam, fusion="nna", chunk=1024):
    """Return (features, target) pairs. Lambda always weights the branch's own bag."""
    if not 0 <= lam <= 1:
        raise ValueError("Lambda must lie in [0, 1]")
    target_a = lam * ya + (1 - lam) * yb
    target_b = lam * yb + (1 - lam) * ya
    if fusion == "concat":
        return [(torch.cat([a, b]), (len(a) * ya + len(b) * yb) / (len(a) + len(b)))]
    if fusion in ("position", "shuffle"):
        n = min(len(a), len(b))
        if fusion == "shuffle":
            a = a[torch.randperm(len(a), device=a.device)]
            b = b[torch.randperm(len(b), device=b.device)]
        return [(lam * a[:n] + (1 - lam) * b[:n], target_a)]
    ab, ba = neighbors(a, b, chunk, farthest=fusion == "farthest")
    forward = (lam * a + (1 - lam) * b[ab], target_a)
    reverse = (lam * b + (1 - lam) * a[ba], target_b)
    return {"a": [forward], "b": [reverse], "dual": [forward, reverse],
            "farthest": [forward, reverse], "nna": [forward, reverse, (a, ya)]}[fusion]
