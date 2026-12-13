# AlignMix

**Distribution-Aware Mixed-Bag Augmentation for Weakly Supervised Whole Slide Image Classification**

[Quick start](#quick-start) · [Patch extraction](#from-slides-to-feature-bags) · [Training](#run-an-experiment) · [Baseline papers and code](#baseline-papers-and-code) · [Reproducibility](docs/protocol.md)

AlignMix augments variable-length bags of frozen patch features. A vanilla MIL model scores the training patches. For each slide, AlignMix finds a compatible partner by comparing attention-weighted prototype distributions with optimal transport (OT). It then aligns the two original bags by nearest neighbors and mixes features and labels in both directions.

```mermaid
flowchart LR
    W["H&E slide"] --> P["Otsu mask<br/>5× · 224 × 224"]
    P --> U["Frozen UNI<br/>N × 1024"]
    U --> V["Vanilla MIL"]
    V --> A["Attention mass<br/>on K prototypes"]
    U --> A
    A --> O["Min OT<br/>among 16 candidates"]
    O --> N["Bidirectional<br/>nearest neighbors"]
    U --> N
    N --> M["Two mixed bags<br/>+ original query"]
    M --> S["Train MIL"]
```

Only the MIL backbone runs at inference. This repository includes ABMIL, DSMIL and ILRA-MIL, patient-level splits, subtype classification, three-gene prediction, evaluation and ablations.

> **Reproducibility note**
>
> This is a manuscript-aligned reference implementation. The training defaults follow Sections 3 and 4.2. Historical experiment code and splits differed in several places. The published code generates new patient-disjoint splits. Historical scores have not been reproduced with this protocol. See [implementation choices and limitations](docs/protocol.md).

## Quick start

Use Python 3.9+ with a compatible PyTorch build. The core pipeline was tested with Python 3.9, PyTorch 2.6, NumPy 2.0 and scikit-learn 1.6.

```bash
git clone https://github.com/lifromzz/AlignMix.git
cd AlignMix
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Try one epoch on synthetic features without downloading slides or encoder weights.

```bash
python -m alignmix.demo --out data/demo
python -m alignmix.train --features data/demo/features --manifest data/demo/split.csv --task nsclc --model abmil --device cpu --epochs 1 --out runs/demo
python -m alignmix.evaluate --run runs/demo/split_0 --device cpu
```

The demo trains Vanilla MIL first, freezes its best validation checkpoint, trains a fresh AlignMix model and evaluates both on the same test set. See `runs/demo/summary.json` for the output. Choose a fresh output directory for each run.

## From slides to feature bags

1. **Slides and labels.** Obtain the WSIs and diagnostic annotations through [TCGA / GDC](https://portal.gdc.cancer.gov/) or [CPTAC / TCIA](https://www.cancerimagingarchive.net/). Use the case identifier to group slides by patient. Mutation experiments use sequenced cases from the [cBioPortal PanCancer Atlas](https://www.cbioportal.org/). Check data-use terms before downloading.
2. **Tissue and patches.** Segment foreground with [Otsu thresholding](https://doi.org/10.1109/TSMC.1979.4310076). Tile tissue at **5×**, with a **224 × 224** window and a stride of **224** pixels in the 5× image. Keep every qualifying patch. [CLAM](https://github.com/mahmoodlab/CLAM) and its [paper](https://doi.org/10.1038/s41551-020-00682-w) provide a related WSI preprocessing workflow.
3. **Frozen encoder.** Use the original [UNI model and weights](https://github.com/mahmoodlab/UNI) from [Chen et al., Nature Medicine, 2024](https://doi.org/10.1038/s41591-024-02857-3). Encode each RGB patch once into a **1024-dimensional** vector. MIL training reads only feature bags. UNI2-h has a different feature dimension.

The optional [preprocessing script](alignmix/preprocess.py) uses OpenSlide and an authorized local UNI v1 state dictionary. Run once per slide. It derives the patch footprint from the objective power at level 0. If the metadata is missing, supply the verified scanning magnification with `--power`.

```bash
python -m pip install -r requirements-preprocess.txt
python -m alignmix.preprocess --slide data/slides/S001.svs --weights weights/pytorch_model.bin --out data/nsclc/features
```

This writes `S001.pt` with `features` of shape `[N, 1024]` and level-0 top-left `coords` of shape `[N, 2]`. A plain tensor is also accepted. The reference mask uses the HSV saturation channel and a thumbnail, followed by morphological closing, contour filtering and a tissue fraction above 0.8. Inspect site-specific masks and scanner metadata before batch extraction. See [preprocessing details](docs/protocol.md#patch-geometry).

## Prepare patient-level splits

Put one bag per slide under `features/`. The `slide_id` must match the filename without the final `.pt`. Provide a cohort CSV with one row per slide. These fictional rows illustrate the schema.

```csv
slide_id,patient_id,label
S001,P001,0
S002,P001,0
S003,P002,1
```

| Task | Class order or gene columns | Evaluation unit |
| --- | --- | --- |
| `nsclc` | 0 LUAD, 1 LUSC | Slide |
| `cptac` | 0 LUAD, 1 LUSC, 2 Normal | Slide |
| `rcc` | 0 KIRC, 1 KIRP, 2 KICH | Slide |
| `kirc-mutations` | VHL, PBRM1, SETD2 | Patient |
| `luad-mutations` | TP53, KRAS, EGFR | Patient |

For the mutation tasks replace `label` with three binary columns, for example `slide_id,patient_id,VHL,PBRM1,SETD2`. Use consistent labels for every slide from the same patient.

```bash
python -m alignmix.split --cohort data/nsclc/cohort.csv --task nsclc --out data/nsclc/splits
```

Subtype tasks use four independent patient hold-outs with approximately 60% training, 20% validation and 20% test patients. Mutation tasks use five hold-outs at approximately 65%, 10% and 25%, stratified by the three-gene combination. To supply an existing split, add a `split` column containing `train`, `val` or `test`. Each split must have disjoint patients and all classes represented.

## Run an experiment

```bash
python -m alignmix.train --task nsclc --model abmil --features data/nsclc/features --manifest data/nsclc/splits --out runs/nsclc-abmil
```

Use `--model dsmil` or `--model ilra` for the other subtype backbones. Pass one split CSV instead of a directory to run a single hold-out. The training seed is `--seed` plus the split index when using a directory. For a standalone CSV, set the intended seed explicitly.

| Training setting | Default |
| --- | --- |
| Optimizer | Ranger, learning rate `1e-4`, weight decay `1e-5` |
| Budget per arm | 50 epochs, one query slide per update |
| Representation | K-means with 4 prototypes, attention summed within each cluster |
| Reference pool | 16 distinct training slides, excluding the query, class-agnostic |
| OT | Squared Euclidean cost, ε = 0.5, 100 log-domain Sinkhorn updates, minimum regularized objective |
| Mixup | λ drawn from Beta(1, 1), both directions and the original query |
| Selection | Mean validation macro ACC and OvR AUC for subtype tasks, validation macro AP for mutation tasks |

An AlignMix subtype run needs at least 17 training slides at the default pool size. Reduce `--pool` for smaller examples. Use `--cache` to keep bags in CPU memory if sufficient RAM is available. Lower `--chunk` to reduce peak nearest-neighbor memory. Use `--vanilla-only` to train just the reference model.

**Outputs** include `config.json` with a manifest fingerprint, `vanilla/` and `alignmix/` with `best.pt`, `last.pt`, `epochs.jsonl` and `metrics.json` in each split directory. The top-level `summary.json` contains split values, means and sample standard deviations. Scores use fractions. Multiply by 100 for percentages.

See [protocol and commands](docs/protocol.md) for masking, cross-cohort transfer, mutation prediction, ablations and metric definitions. Run `python -m alignmix.train --help` for all options.

## Baseline papers and code

### Augmentation methods

The first column uses the names in Section 4.3. Variants in the same row share a paper. The [comparison guide](docs/comparisons.md) explains how each method was adapted to frozen patch features.

| Method | Paper | Code |
| --- | --- | --- |
| Mixup | [Zhang et al., ICLR 2018](https://arxiv.org/abs/1710.09412) | [Original Mixup](https://github.com/facebookresearch/mixup-cifar10) · [Bag example](alignmix/comparisons.py#L9) |
| RankMix | [Chen and Lu, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Chen_RankMix_Data_Augmentation_for_Weakly_Supervised_Learning_of_Classifying_Whole_CVPR_2023_paper.html) | [RankMix](https://github.com/willpower057/RankMix) |
| PseMix, InsMix (InstanceMix) | [Liu et al., IEEE TMI 2024](https://doi.org/10.1109/TMI.2024.3351213) | [PseMix](https://github.com/liupei101/PseMix) · [Instance mixing](https://github.com/liupei101/PseMix/blob/main/utils/core.py) |
| SlideMix | Cross-slide sampling baseline defined in Section 4.3 | [Local example](alignmix/comparisons.py#L19) |
| MixUpMIL, MixUpMIL-inter-v1, MixUpMIL-inter-v2 | [Gadermayr et al., MICCAI 2023](https://doi.org/10.1007/978-3-031-43987-2_46) | [MixUp-MIL](https://gitlab.com/mgadermayr/mixupmil) · [Training code](https://gitlab.com/mgadermayr/mixupmil/-/blob/main/dsmil-wsi/train_test.py) |
| ReMix, ReMix-replace, ReMix-append, ReMix-interp., ReMix-cov | [Yang et al., MICCAI 2022](https://doi.org/10.1007/978-3-031-16434-7_4) | [ReMix](https://github.com/TencentAILabHealthcare/ReMix) |
| DPBAug | [Dong et al., IEEE TMI 2025](https://doi.org/10.1109/TMI.2025.3569941) | [DPBAug](https://github.com/JiuyangDong/DPBAug) |
| ECMix | [He et al., Comput. Med. Imaging Graph. 2025](https://doi.org/10.1016/j.compmedimag.2025.102495) | [Local example](alignmix/comparisons.py#L29) |
| MAP-MIL | [Liu et al., Expert Systems with Applications 2026](https://doi.org/10.1016/j.eswa.2025.130525) | [MAP-MIL](https://github.com/Pikachu-one/MAP-MIL) |
| AdaPse, MergeUp, SWS-MIL | [Ouyang et al., IEEE BIBM 2025](https://doi.org/10.1109/BIBM66473.2025.11356340) | [SWSMIL](https://github.com/SWS-MIL/SWSMIL) |
| BDTA (BTDA-MIL in the paper) | [Xu et al., IEEE BIBM 2025](https://doi.org/10.1109/BIBM66473.2025.11356350) | [Local example](alignmix/comparisons.py#L36) |
| RECIPE | [Dasdelen et al., arXiv 2026](https://arxiv.org/abs/2606.25770) | [RECIPE](https://github.com/marrlab/RECIPE) |

The local examples illustrate individual operations. We could not verify author repositories for ECMix or BTDA-MIL. Each upstream repository has its own training protocol and terms.

### MIL backbones

The Vanilla baseline trains each [backbone](alignmix/models.py) on the original bags without augmentation.

| Backbone | Paper | Code |
| --- | --- | --- |
| ABMIL | [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html) · ICML 2018 | [AttentionDeepMIL](https://github.com/AMLab-Amsterdam/AttentionDeepMIL) |
| DSMIL | [Dual-Stream Multiple Instance Learning Network for Whole Slide Image Classification With Self-Supervised Contrastive Learning](https://openaccess.thecvf.com/content/CVPR2021/html/Li_Dual-Stream_Multiple_Instance_Learning_Network_for_Whole_Slide_Image_Classification_CVPR_2021_paper.html) · CVPR 2021 | [dsmil-wsi](https://github.com/binli123/dsmil-wsi) |
| ILRA-MIL | [Exploring Low-Rank Property in Multiple Instance Learning for Whole Slide Image Classification](https://openreview.net/forum?id=01KmhBsEPFO) · ICLR 2023 | [low_rank_wsi](https://github.com/jinxixiang/low_rank_wsi) |

The optimizer follows [Ranger](https://github.com/lessw2020/Ranger-Deep-Learning-Optimizer). The log-domain OT implementation is informed by [SinkhornAutoDiff](https://github.com/gpeyre/SinkhornAutoDiff).

## Citation

If you use this implementation, please cite the accompanying manuscript and the relevant upstream work.

```bibtex
@misc{li_alignmix,
  title = {{AlignMix}: Distribution-Aware Mixed-Bag Augmentation for Weakly Supervised Whole Slide Image Classification},
  author = {Li, Xiaoyu and Zou, Haitao and Zeng, Wenwu and Li, Guanting and Dou, Yutao and Liu, Yaoyu and Luo, Jiadi and Peng, Shaoliang},
  howpublished = {Manuscript},
  url = {https://github.com/lifromzz/AlignMix}
}
```

This repository contains research code. No patient records, slide identifiers, feature tensors, model weights or manuscript files are distributed.
