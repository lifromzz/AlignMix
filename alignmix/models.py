"""Single-slide versions of the three project backbones.

The forward contract is (class logits, label-free patch attention, slide vector).
Parameter names preserve the project student state dictionaries.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ABMIL(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, 512), nn.Tanh(), nn.Linear(512, 1))
        self.classifier = nn.Sequential(nn.Linear(dim, classes))

    def forward(self, x):
        weights = self.attention(x).flatten().softmax(0)
        pooled = weights @ x
        return self.classifier(pooled), weights, pooled


class DSMIL(nn.Module):
    """Project DSMIL variant with a feature projector and two logit streams."""
    def __init__(self, dim, classes):
        super().__init__()
        self.feat_proj = nn.Module()
        self.feat_proj.projecter = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.i_classifier = nn.Module()
        self.i_classifier.fc = nn.Sequential(nn.Linear(dim, classes))
        self.b_classifier = nn.Module()
        self.b_classifier.q = nn.Linear(dim, 1024)
        self.b_classifier.v = nn.Sequential(nn.Dropout(0.5), nn.Linear(dim, 1024))
        self.b_classifier.fcc = nn.Conv1d(classes, classes, kernel_size=1024)

    def forward(self, x):
        h = self.feat_proj.projecter(x)
        scores = self.i_classifier.fc(h)
        maxima, critical = scores.max(0)
        q = self.b_classifier.q(h)
        attn = (q @ q[critical].T / q.size(1) ** 0.5).softmax(0)
        vectors = attn.T @ self.b_classifier.v(h)
        bag = self.b_classifier.fcc(vectors.unsqueeze(0)).flatten()
        # Every class column is normalized over instances. No true class is needed.
        return (bag + maxima) / 2, attn.mean(1), vectors.mean(0)


class Attention(nn.Module):
    def __init__(self, query_dim, key_dim, gated):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(256, 8, batch_first=True)
        self.fc_q = nn.Linear(query_dim, 256)
        self.fc_k = nn.Linear(key_dim, 256)
        self.fc_v = nn.Linear(key_dim, 256)
        self.ln0 = nn.LayerNorm(256)
        self.ln1 = nn.LayerNorm(256)
        self.fc_o = nn.Linear(256, 256)
        self.gate = nn.Sequential(nn.Linear(query_dim, 256), nn.SiLU()) if gated else None

    def forward(self, queries, context):
        q = self.fc_q(queries)
        h, weights = self.multihead_attn(q, self.fc_k(context), self.fc_v(context))
        h = self.ln0(h + q)
        h = self.ln1(h + F.relu(self.fc_o(h)))
        if self.gate is not None:
            h = h * self.gate(queries)
        return h, weights


def seed_vector():
    return nn.Parameter(nn.init.xavier_uniform_(torch.empty(1, 1, 256)))


class LowRankBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.latent = seed_vector()
        self.project_forward = Attention(256, dim, gated=True)
        self.project_backward = Attention(dim, 256, gated=True)

    def forward(self, x):
        latent, _ = self.project_forward(self.latent, x)
        return self.project_backward(x, latent)[0]


class ILRA(nn.Module):
    """Two gated low-rank blocks and single-seed non-local pooling."""
    def __init__(self, dim, classes):
        super().__init__()
        self.gab_blocks = nn.ModuleList([LowRankBlock(dim), LowRankBlock(256)])
        self.pooling = nn.Module()
        self.pooling.S = seed_vector()
        self.pooling.mha = Attention(256, 256, gated=False)
        self.classifier = nn.Linear(256, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)

    def forward(self, x):
        h = x.unsqueeze(0)
        for block in self.gab_blocks:
            h = block(h)
        pooled, weights = self.pooling.mha(self.pooling.S, h)
        vector = pooled.flatten()
        return self.classifier(vector), weights.flatten(), vector


MODELS = {"abmil": ABMIL, "dsmil": DSMIL, "ilra": ILRA}
