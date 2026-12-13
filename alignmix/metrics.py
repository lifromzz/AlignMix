"""Metrics in [0, 1] except MCC in [-1, 1]."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, matthews_corrcoef, roc_auc_score)


def metrics(rows, probabilities, multilabel):
    if multilabel:
        by_patient = defaultdict(list)
        targets = {}
        for row, prob in zip(rows, probabilities):
            by_patient[row.patient].append(prob)
            targets[row.patient] = row.target
        y = np.array([targets[p] for p in by_patient])
        prob = np.array([np.mean(v, axis=0) for v in by_patient.values()])
        return {"ap": average_precision_score(y, prob, average="macro"),
                "auc": roc_auc_score(y, prob, average="macro"),
                "f1": f1_score(y, prob >= 0.5, average="macro", zero_division=0)}
    y = np.array([r.target[0] for r in rows])
    p = np.asarray(probabilities)
    pred = p.argmax(1)
    auc = roc_auc_score(y, p[:, 1] if p.shape[1] == 2 else p, multi_class="ovr", average="macro")
    return {"acc": balanced_accuracy_score(y, pred), "auc": auc,
            "f1": f1_score(y, pred, average="macro", zero_division=0),
            "mcc": matthews_corrcoef(y, pred)}
