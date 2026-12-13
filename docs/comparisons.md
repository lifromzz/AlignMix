# Comparison methods and code provenance

[Return to the README](../README.md)

The table follows Section 4.3 and the comparison tables. An upstream link identifies the reference method. Results on frozen UNI bags also depend on the shared backbone, pairing rules, label construction, patient splits and evaluation code. Running an upstream repository with its defaults can produce a different experiment.

| Manuscript label | Code reference | Scope of the comparison |
| --- | --- | --- |
| Vanilla | [Training loop](../alignmix/train.py) and [MIL models](../alignmix/models.py) | Train the same backbone on original bags only. |
| Mixup | [Zhang et al.](https://github.com/facebookresearch/mixup-cifar10) · [bag example](../alignmix/comparisons.py) | Randomly crop the larger bag before interpolation. The cropping rule is specific to variable-length bags. |
| RankMix | [Chen and Lu, RankMix](https://github.com/willpower057/RankMix) | Rank instances by model scores and retain a common number before mixing. |
| PseMix | [Liu et al., PseMix](https://github.com/liupei101/PseMix) | Form phenotype-stratified pseudo-bags and mix selected content. |
| SlideMix | [Project example](../alignmix/comparisons.py) | Uniformly sample from both bags and weight the target by the realized proportions. This name denotes the Section 4.3 operator. |
| InsMix / InstanceMix | [PseMix augmentation code](https://github.com/liupei101/PseMix/blob/main/utils/core.py) | Use the instance-level control without pseudo-bag construction. |
| MixUpMIL | [Gadermayr et al., MixUpMIL](https://gitlab.com/mgadermayr/mixupmil) | Shuffle and interpolate patches within one bag. |
| MixUpMIL-inter-v1, MixUpMIL-inter-v2 | [MixUpMIL training implementation](https://gitlab.com/mgadermayr/mixupmil/-/blob/main/dsmil-wsi/train_test.py) | Align cardinality and shuffle across slides. v1 pairs within class. v2 allows cross-class pairs. |
| ReMix, ReMix-replace, ReMix-append, ReMix-interp., ReMix-cov | [Yang et al., ReMix](https://github.com/TencentAILabHealthcare/ReMix) | Prototype pool with joint, replacement, append, interpolation and covariance-shift variants. |
| DPBAug | [Dong et al., DPBAug](https://github.com/JiuyangDong/DPBAug) | Pseudo-bag augmentation. The mutation comparison has its own two-stage Adam schedule and auxiliary branch. |
| ECMix | [He et al., paper](https://pubmed.ncbi.nlm.nih.gov/39921929/) · [component interpolation example](../alignmix/comparisons.py) | Interpolation after component correspondence has already been established. The example omits entity discovery and the full learning framework. |
| MAP-MIL | [Liu et al., MAP-MIL](https://github.com/Pikachu-one/MAP-MIL) | The comparison uses the mask-enhancement branch for attention-guided compaction. |
| AdaPse, MergeUp, SWS-MIL | [Ouyang et al., SWSMIL](https://github.com/SWS-MIL/SWSMIL) | Confidence-adaptive pseudo-bags, low-attention merging and their combination, respectively. |
| BDTA | [Xu et al., BTDA-MIL paper](https://doi.org/10.1109/BIBM66473.2025.11356350) · [bag transformation example](../alignmix/comparisons.py) | The cited paper spells the acronym **BTDA**. The example illustrates score sorting, duplication and splicing of two same-class bags. |
| RECIPE | [Dasdelen et al., RECIPE](https://github.com/marrlab/RECIPE) · [paper](https://arxiv.org/abs/2606.25770) | Cluster training embeddings, resample bags by class and rank with MC dropout. The selected synthetic set is 10% of the real training set. |

No corresponding author repository was verified for ECMix or BTDA-MIL. The functions in [comparisons.py](../alignmix/comparisons.py) are illustrative operators with explicit inputs. They have no claim to reproduce the authors' pipelines or the historical comparison scores. The training CLI runs Vanilla and AlignMix. Third-party training code, weights and datasets are not bundled.

## Backbone and preprocessing references

- Ilse, Tomczak and Welling. [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html). [Code](https://github.com/AMLab-Amsterdam/AttentionDeepMIL).
- Li, Li and Eliceiri. [Dual-Stream Multiple Instance Learning Network for Whole Slide Image Classification With Self-Supervised Contrastive Learning](https://github.com/binli123/dsmil-wsi). The repository includes the paper and implementation.
- Xiang and Zhang. [Exploring Low-Rank Property in Multiple Instance Learning for Whole Slide Image Classification](https://github.com/jinxixiang/low_rank_wsi). The release uses two low-rank blocks.
- Otsu. [A Threshold Selection Method from Gray-Level Histograms](https://doi.org/10.1109/TSMC.1979.4310076). IEEE Transactions on Systems, Man, and Cybernetics, 1979.
- Lu et al. [Data-efficient and weakly supervised computational pathology on whole-slide images](https://doi.org/10.1038/s41551-020-00682-w). [CLAM workflow](https://github.com/mahmoodlab/CLAM).
- Chen et al. [Towards a general-purpose foundation model for computational pathology](https://doi.org/10.1038/s41591-024-02857-3). [UNI code and access instructions](https://github.com/mahmoodlab/UNI).
