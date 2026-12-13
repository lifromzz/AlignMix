# Reproduction guide

[Return to the README](../README.md) · [Comparison sources](comparisons.md)

## Reading the implementation

| Manuscript | What to inspect |
| --- | --- |
| Sections 3.1–3.2 | [Backbones](../alignmix/models.py) return logits, normalized patch attention and a slide vector. |
| Sections 3.3–3.4 | [Candidate sampling, prototypes, Sinkhorn and retrieval](../alignmix/augment.py) run outside autograd. |
| Section 3.5 | [Nearest-neighbor search and mix](../alignmix/augment.py) operate on all original patch features. |
| Section 4.2 | [Patient splits](../alignmix/split.py), [data checks](../alignmix/data.py), [training](../alignmix/train.py) and [metrics](../alignmix/metrics.py) define the evaluation protocol. |
| Sections 4.6–4.11 | [Training options](../alignmix/train.py) and [evaluation](../alignmix/evaluate.py) support limited data, masking, external cohorts, mutation tasks and ablations. |

### Patch geometry

For level-0 objective power `P`, a 224-pixel tile at 5× spans approximately `224 × P / 5` level-0 pixels. A slide scanned at 40× therefore uses a 1792-pixel footprint and stride at level 0. OpenSlide reads a suitable pyramid level and the tile is resized to 224 × 224 when needed. A level index alone cannot specify magnification across scanners.

The reference implementation computes an Otsu mask on a thumbnail with a maximum side of 4096 pixels. It applies a 7-pixel median filter, a 20 × 20 closing kernel and a minimum contour area of 1000 thumbnail pixels. These engineering choices can affect patch counts. The exact historical masks, coordinates and scanner settings are unavailable in this release. UNI v1 receives RGB values scaled to [0, 1], with channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

### Training and inference

1. Fit Vanilla MIL on the current training subset and select on validation data. Freeze the selected model in evaluation mode. The new student is initialized from the same seed as Vanilla.
2. Fit K-means to each training slide, using one random initialization and up to 50 Lloyd updates. Cluster centers are ordinary means. Sum the patch attention inside each cluster and renormalize. A short bag can have fewer than K nonempty clusters. Padding carries zero mass.
3. Draw a fresh pool for every query without replacement. Compare squared Euclidean prototype costs with 100 log-domain Sinkhorn updates. Rank by `sum(C * T) + ε sum(T * log(T))`, with zero contribution at zero flow. Inspect `ot_l1_mean` and `ot_l1_max` in the epoch log. They summarize the larger of the two marginal L1 residuals for selected pairs. A fixed iteration budget gives an approximate solution and can leave substantial residuals.
4. Given query A and partner B, match each patch to its closest patch in the other bag. The A branch uses `λ A + (1 − λ) B_aligned` and `λ y_A + (1 − λ) y_B`. The B branch uses `λ B + (1 − λ) A_aligned` and `λ y_B + (1 − λ) y_A`. The two lengths can differ. The tiled search bounds memory while retaining all instances.
5. Average the two soft-target cross-entropies and the original query loss with equal weights. At inference, use the selected student's logits directly.

### What can be reproduced

The code targets the manuscript equations. The archived research scripts contained multiple experimental variants. Historical metrics cannot be assigned to this release without rerunning training.

| Decision | Release behavior |
| --- | --- |
| Splits | Independent patient hold-outs. Legacy slide-level spreadsheets are excluded. The loader rejects a patient assigned to multiple partitions, duplicate slide IDs and invalid labels. |
| Input bags | No silent removal of short bags or missing files. Legacy dictionaries with `l3` or the first input-width columns of `l34` are supported. Check the encoder and dimension yourself before combining sources. |
| Attention | Tanh ABMIL in both stages. DSMIL averages class attention columns to keep matching independent of ground-truth labels. ILRA averages pooling heads. |
| Matching | Always exclude the query. The optional `--objective transport` uses only the transport term for ranking while keeping entropic Sinkhorn updates. |
| Targets | Both directions match their feature coefficients. Additional label smoothing is off by default. Use `--smoothing 0.1` to study that historical choice. |
| Selection | Highest mean of validation ACC and AUC, first checkpoint on ties. ACC means mean per-class recall (balanced accuracy). F1 is macro across classes, including both classes for NSCLC. AUC is macro OvR, with class 1 sufficient for binary AUC. MCC uses the full confusion matrix. |
| Statistics | Sample standard deviation across runs. Repeated hold-outs may test a patient multiple times across runs. No patient may cross partitions within a run. |

The package omits historical checkpoints, predictions, private manifests, analysis notebooks, timing scripts and third-party training suites. The diagrams and published tables cannot be regenerated from the small synthetic demo.

## Additional experiments

Run each variant with a fresh `--out` path and the same feature files and manifests. For parameter selection compare the validation entries in `metrics.json` across every split. Keep held-out test scores separate.

| Experiment | Flags |
| --- | --- |
| Limited training data | `--fraction 0.25`, `0.5` or `0.75`. Both arms see the same training slides. |
| Pool size | `--pool 2`, `4`, `8` or `16` |
| Prototype count | `--clusters 2`, `4`, `8` or `16` |
| Candidate selection | `--pair min`, `max` or `random` |
| Class constraint | `--constraint any`, `same` or `different`. Only the latter two inspect targets. |
| Representation | `--representation mean`, `embedding`, `cosine` (all prototype pairs), `uniform` (OT), `attention` (default OT), `centroid`, `chamfer` or `energy` |
| Fusion | `--fusion concat`, `position`, `shuffle`, `farthest`, `a`, `b`, `dual` or `nna`. Only `nna` includes the original query. |

### Masking

The random mask is reset to the same seed in both arms. The attention mask is always computed with the selected Vanilla model. Each example removes 40% of the test patches. Other manuscript rates are 0.2, 0.6 and 0.8.

```bash
python -m alignmix.evaluate --run runs/nsclc-abmil/split_0 --mask 0.4 --mask-type random
python -m alignmix.evaluate --run runs/nsclc-abmil/split_0 --mask 0.4 --mask-type attention
```

### External lung cohort

Use the opposite cohort's unsplit CSV and features. Normal slides are excluded. The first two logits are normalized over LUAD and LUSC. No target fine-tuning is performed. The archived external evaluations used final-epoch checkpoints, so specify `last` here. The default `best` selects by source validation.

```bash
python -m alignmix.evaluate --run runs/nsclc-abmil/split_0 --external data/cptac/cohort.csv --features data/cptac/features --checkpoint last
```

### Mutation prediction

```bash
python -m alignmix.split --task kirc-mutations --cohort data/kirc/cohort.csv --out data/kirc/splits
python -m alignmix.train --task kirc-mutations --model ilra --features data/kirc/features --manifest data/kirc/splits --out runs/kirc-ilra
```

Use ABMIL or ILRA-MIL. All training slides belonging to the query patient are excluded from the candidate pool. Following the local multi-label implementation, each of the three BCE terms receives weight 0.5. Average sigmoid probabilities within each patient, select the highest validation macro AP, then score test macro AP, AUROC and gene-wise F1 at a threshold of 0.5. Use `luad-mutations` and the corresponding gene columns for the second cohort.
