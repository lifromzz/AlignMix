"""Illustrative feature-space operators for Section 4.3.

These examples explain the project variants where no matching upstream code
was confirmed. They do not implement full third-party training pipelines.
"""
import torch


def mixup(a, b, ya, yb, lam):
    """Crop the larger bag uniformly to the size of the smaller bag."""
    n = min(len(a), len(b))
    if len(a) > n:
        a = a[torch.randperm(len(a), device=a.device)[:n]]
    if len(b) > n:
        b = b[torch.randperm(len(b), device=b.device)[:n]]
    return lam * a + (1 - lam) * b, lam * ya + (1 - lam) * yb


def slide_mix(a, b, ya, yb, lam):
    """Random cross-slide subsampling with the realized instance proportion."""
    n, m = round(lam * len(a)), round((1 - lam) * len(b))
    if n + m == 0:
        n = 1
    x = a[torch.randperm(len(a), device=a.device)[:n]]
    z = b[torch.randperm(len(b), device=b.device)[:m]]
    return torch.cat((x, z)), (n * ya + m * yb) / (n + m)


def component_mix(a, b, ya, yb, lam):
    """ECMix illustration on two already aligned sets of component vectors."""
    if a.shape != b.shape:
        raise ValueError("Supply one corresponding vector per component in each bag")
    return lam * a + (1 - lam) * b, lam * ya + (1 - lam) * yb


def bag_transform(a, b, attention_a, attention_b, cut):
    """BTDA illustration on consecutive same-class bags. Caller enforces class equality.

    Sort, duplicate the leading segment in A, and splice A's prefix to B's suffix.
    """
    a = a[attention_a.flatten().argsort(descending=True)]
    b = b[attention_b.flatten().argsort(descending=True)]
    if not 0 < cut < min(len(a), len(b)):
        raise ValueError("Use a cut inside both bags")
    return torch.cat((a, a[:cut])), torch.cat((a[:cut], b[cut:]))
