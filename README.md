# MetalDefectSSL-Benchmark

## Self-Supervised Learning and Handcrafted Features for Steel Surface Defect Classification

Code, experimental notebooks, statistical analyses and supporting results for the research manuscript:

> **When does self-supervised pretraining pay off? A controlled comparison with handcrafted features for steel surface defect classification**
>
> Kanchi K Sen, R Pranav, Patrick Davis Jerry and Nadera Beevi S.

Manuscript prepared for submission to the **Journal of Intelligent Manufacturing**, Springer Nature.

---

## Overview

Automated steel surface inspection requires reliable image representations for identifying manufacturing defects. Although self-supervised learning can extract meaningful representations from unlabelled images, its advantages over compact handcrafted descriptors and readily available pretrained networks require careful evaluation.

This study investigates when domain-specific self-supervised pretraining provides meaningful benefits for steel surface defect classification and whether the benefits of handcrafted feature fusion persist as the learned representation becomes stronger.

The study compares:

- Cubic B-spline geometric features
- Sobel gradient statistics
- Local Binary Pattern (LBP) features
- Haar wavelet features
- SimCLR representations trained from scratch
- Frozen ImageNet-pretrained ResNet-18 representations
- Frozen DINOv2-small representations
- End-to-end supervised fine-tuning of ImageNet-pretrained ResNet-18
- Handcrafted and self-supervised feature fusion

The objective is not to introduce a new state-of-the-art neural architecture, but to provide a controlled empirical comparison that supports informed model selection for industrial surface inspection.

---

## Research Background

This project originated as **METALYX**, an academic research project investigating self-supervised learning for metal surface defect classification.

The initial research question was:

> Can geometric features extracted using cubic B-splines complement SimCLR representations and improve steel surface defect classification?

Initial experiments showed that adding B-spline features improved a SimCLR model trained for 50 epochs.

This motivated further investigations into:

1. Whether the improvement was specific to B-spline geometry.
2. Whether simpler handcrafted descriptors could provide similar benefits.
3. Whether the improvement persisted with stronger SimCLR configurations.
4. How different pretraining budgets affected feature-fusion performance.
5. Whether the findings generalised to a more challenging dataset.
6. Whether domain-specific self-supervised pretraining offered advantages over frozen ImageNet features when class labels were scarce.
7. Whether those advantages persisted against frozen DINOv2 and supervised ImageNet fine-tuning.

Earlier work also investigated a 51-dimensional representation named **EAMSC-BS (Edge-Aware Multiscale Curvature and B-Spline Features)**.

EAMSC-BS remains part of the project's experimental history. It is not presented as the principal contribution of the current manuscript.

---

## Research Contributions

The main contributions of this study are:

- A controlled comparison of compact handcrafted descriptors, self-supervised representations and pretrained neural networks.

- An investigation of how handcrafted feature-fusion benefits change with the strength of the self-supervised representation.

- An evaluation of five SimCLR pretraining budgets: 25, 50, 100, 200 and 300 epochs, using repeated training seeds and budget-specific learning-rate schedules.

- A group-disjoint evaluation on GC10-DET using inferred strip identifiers, reducing the risk of closely related images appearing across training, validation and test partitions.

- A comprehensive class-label-efficiency analysis using 5%, 10%, 25%, 50% and 100% of the training class labels.

- Comparisons against modern frozen DINOv2 representations and supervised ImageNet fine-tuning, using matched data partitions and labelled subsets.

- Statistical evaluation using paired bootstrap confidence intervals, exact McNemar tests, Holm correction and Bonferroni-adjusted intervals where applicable.

- An investigation of computational costs, probability calibration and practical representation selection for steel surface inspection.

---

## Feature Representations

| Representation | Dimensions | Description |
|---|---:|---|
| B-spline | 10 | Contour counts, lengths, areas, curvature and tangent-direction statistics |
| Gradient | 3 | Mean, standard deviation and 90th percentile of Sobel gradient magnitude |
| LBP | 54 | Multiscale uniform Local Binary Pattern histograms |
| Haar wavelet | 18 | Statistical summaries of three-level Haar wavelet detail sub-bands |
| All handcrafted features | 85 | Concatenation of the four handcrafted descriptors |
| SimCLR ResNet-18 | 512 | Self-supervised representation learned from training images |
| Frozen ImageNet ResNet-18 | 512 | Representation extracted from a supervised pretrained network |
| Frozen DINOv2-small | 384 | Class-token representation from a general-purpose self-supervised vision transformer |
| Fine-tuned ImageNet ResNet-18 | — | End-to-end supervised classifier with a ten-class output head |

### Feature Fusion

| Fusion representation | Dimensions |
|---|---:|
| SimCLR + B-spline | 522 |
| SimCLR + Gradient | 515 |
| SimCLR + LBP | 566 |
| SimCLR + Haar wavelet | 530 |

Feature concatenation is used as an established fusion method rather than a newly proposed architecture.

---

## Methodology

### B-Spline Feature Extraction

The geometric descriptor is extracted using:

1. Grayscale image preprocessing.
2. Gaussian smoothing.
3. Canny edge detection with thresholds of 40 and 120.
4. Contour extraction.
5. Selection of the 20 longest contours for spline fitting.
6. Cubic parametric smoothing spline fitting.
7. Curvature and tangent-direction analysis.
8. Aggregation into a 10-dimensional geometric feature vector.

The spline smoothing parameter is:

```text
s = max(1, 0.05 × n)
```

where `n` is the number of contour points after removing repeated neighbouring points.

Each fitted spline is evaluated at 100 equally spaced parameter values.

When no valid contour can be fitted, the descriptor is represented by a zero vector.

This limitation is particularly relevant for low-contrast defects, where reliable contours may not be available.

### Gradient Features

The gradient representation consists of three statistics calculated from the magnitude of the 3 × 3 Sobel gradient:

- Mean
- Standard deviation
- 90th percentile

### Local Binary Patterns

The LBP representation consists of normalised histograms of uniform patterns using:

- 8 neighbours at radius 1
- 16 neighbours at radius 2
- 24 neighbours at radius 3

The resulting representation contains 54 features.

### Haar Wavelet Features

A three-level Haar wavelet transform is applied to each grayscale image.

The mean absolute value and standard deviation of each detail sub-band are extracted, producing an 18-dimensional texture representation.

### SimCLR Self-Supervised Learning

SimCLR uses:

- ResNet-18 encoder without ImageNet initialisation.
- A two-layer projection head.
- A 128-dimensional contrastive projection.
- Two augmented views of each training image.
- Normalised Temperature-scaled Cross-Entropy (NT-Xent) loss.
- Cosine similarity between projected representations.

After pretraining, the projection head is discarded and the 512-dimensional encoder output is used for downstream classification.

### SimCLR Configurations

| Parameter | Initial configuration | Stronger configuration |
|---|---|---|
| Encoder | ResNet-18 | ResNet-18 |
| Pretraining epochs | 50 | 300 |
| Batch size | 32 | 256 |
| Temperature | 0.5 | 0.2 |
| Optimiser | Adam | AdamW |
| Learning rate | 0.001 | Peak 0.001 |
| Learning-rate schedule | Constant | 10-epoch warm-up and cosine decay |
| Random crop area | 0.8–1.0 | 0.2–1.0 |
| Flips | Horizontal | Horizontal and vertical |
| Gaussian blur | Kernel 23, probability 0.5 | Kernel 23, probability 0.5 |
| Input normalisation | None | Training-set statistics |
| Training seeds | 1 | 3 |

The initial and stronger configurations differ in multiple settings. Their comparison does not independently identify the effect of any individual hyperparameter.

### Training-Budget Evaluation

The stronger configuration is evaluated at:

```text
25, 50, 100, 200 and 300 epochs
```

Each budget is trained separately with its own complete warm-up and cosine learning-rate schedule.

Consequently, this experiment compares complete pretraining budgets rather than isolating the causal effect of epoch count alone.

### Downstream Classification

For the main full-label comparison of fixed representations, the following ten-candidate classifier grid is used:

| Classifier | Hyperparameters |
|---|---|
| Logistic Regression | C = 0.1, 1, 10 |
| RBF Support Vector Machine | C = 0.1, 1, 10 |
| Random Forest | 300, 500 trees |
| Extra Trees | 300, 500 trees |

The classifier with the highest validation macro-F1 is selected for test evaluation.

For the main log-loss fusion analysis and the label-efficiency comparison of fixed representations, a fixed class-balanced logistic regression classifier with `C = 1` is used.

Feature standardisation is fitted using training-partition statistics, or labelled training-subset statistics in the label-efficiency analysis.

The supervised fine-tuning baseline instead learns its classification head and backbone end to end.

---

## Label-Efficiency Evaluation

### Experiment 21: Class-Label Efficiency

The label-efficiency experiment evaluates the following fractions of available training class labels:

| Label fraction | Mean labelled crops per fold |
|---|---:|
| 5% | 105 |
| 10% | 203 |
| 25% | 501 |
| 50% | 998 |
| 100% | 1,990 |

The experimental protocol uses:

- The same five GC10-DET folds across representations.
- Identical class-stratified labelled subsets.
- Ten nested labelled subsets per fraction below 100%.
- At least two labelled crops per class.
- One complete labelled subset at 100%.
- Stored SimCLR encoders trained for 100 and 300 epochs.
- Fixed class-balanced logistic regression with `C = 1`.
- Standardisation fitted using labelled training crops only.
- No validation labels for classifier selection.

SimCLR is pretrained without class labels on all training crops within each fold.

Existing bounding-box annotations are required for defect crop preparation. Therefore, the experiment evaluates class-label efficiency rather than the elimination of all annotation requirements.

### Experiment 22: Frozen DINOv2

A modern general-purpose self-supervised vision transformer is evaluated as a frozen feature extractor.

| Parameter | Setting |
|---|---|
| Model | `facebook/dinov2-small` |
| Input resolution | 224 × 224 |
| Feature representation | CLS token |
| Feature dimensions | 384 |
| Normalisation | ImageNet mean and standard deviation |
| Backbone | Frozen |
| Downstream classifier | Class-balanced logistic regression |
| Regularisation | C = 1 |

Model checkpoint revision:

```text
ed25f3a31f01632728cabb09d1542f84ab7b0056
```

Model source:

https://huggingface.co/facebook/dinov2-small

DINOv2 uses the same crops, folds and labelled subsets as Experiment 21.

### Experiment 23: Supervised ImageNet Fine-Tuning

An ImageNet-pretrained ResNet-18 is fine-tuned end to end using only the labelled training crops.

| Parameter | Setting |
|---|---|
| Architecture | ResNet-18 |
| Initial weights | IMAGENET1K_V1 |
| Batch size | 64 |
| Minimum training epochs | 20 |
| Minimum optimisation steps | 200 |
| Backbone learning rate | 0.0001 |
| Classification head learning rate | 0.001 |
| Weight decay | 0.0001 |
| Learning-rate schedule | Cosine decay per step |
| Loss function | Class-balanced cross-entropy |
| Augmentation | Horizontal and vertical flips |
| Batch normalisation | Running statistics frozen |
| Checkpoint selection | Last training step |

One training seed is used for each labelled subset below 100% label availability, and three seeds are used with all labels.

No validation labels are used for checkpoint selection.

Experiments 22 and 23 were added after the Experiment 21 results were known. Their configurations and primary comparisons were locked before their respective results were obtained.

These experiments compare practical model-selection alternatives rather than isolating the causal effects of architecture, pretraining objective or pretraining dataset size.

---

## Datasets

### NEU-DET

The NEU steel surface defect dataset contains 1,800 grayscale images of size 200 × 200 pixels across six defect categories:

- Crazing
- Inclusion
- Patches
- Pitted surface
- Rolled-in scale
- Scratches

One byte-identical duplicate is excluded, leaving 1,799 unique images.

The frozen data partition is:

| Partition | Images |
|---|---:|
| Training | 1,151 |
| Validation | 360 |
| Internal test | 288 |
| Total | 1,799 |

Split seed:

```text
42
```

Recorded split manifest SHA-256 prefix:

```text
31aa935d6ccb
```

The NEU-DET test partition was used during earlier project development. Results on this partition are therefore interpreted as internal benchmark results rather than independent confirmation.

Dataset source:

https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm

### GC10-DET

GC10-DET is a more challenging steel surface defect dataset containing ten defect categories:

- Punching hole
- Welding line
- Crescent gap
- Water spot
- Oil spot
- Silk spot
- Inclusion
- Rolled pit
- Crease
- Waist folding

The study uses a public annotated dataset distribution from Hugging Face:

https://huggingface.co/datasets/lzhzj/gc10-det

Dataset revision:

```text
f02fd37e11b3989e313638e2a8bb49571688b34b
```

The selected distribution contains 2,292 annotated source images.

Following annotation-based defect cropping, filtering and duplicate-crop removal, the classification dataset contains:

- 3,316 defect crops.
- 465 filename-derived groups interpreted as strip identifiers.
- 10 defect classes.
- 5 group-disjoint folds.

The correspondence between the inferred identifiers and physical steel strips has not been independently confirmed.

Existing bounding-box and class annotations are used during crop preparation. Class labels are not supplied to SimCLR during representation pretraining.

### GC10-DET Fold Distribution

| Fold | Defect crops |
|---|---:|
| Fold 0 | 680 |
| Fold 1 | 581 |
| Fold 2 | 655 |
| Fold 3 | 649 |
| Fold 4 | 751 |
| Total | 3,316 |

Each fold serves once as the test partition, with the next fold serving as validation data and the remaining three folds used for training.

All crops sharing the same inferred strip identifier are assigned to the same fold.

The final SimCLR evaluation includes:

```text
5 pretraining budgets × 5 folds × 3 seeds = 75 model runs
```

Original dataset reference:

Lv et al. (2020). Deep metallic surface defect detection: The new benchmark and detection network. Sensors, 20(6), 1562.

https://doi.org/10.3390/s20061562

### X-SDD — Historical Exploratory Evaluation

Earlier project development also investigated X-SDD, which contains hot-rolled steel strip defects across seven classes.

The exploratory evaluation used:

- 1,351 unique images.
- A stratified data partition.
- 271 test images.

The stronger SimCLR configuration and Haar wavelet descriptor were not evaluated on X-SDD.

These results are retained for research transparency but are not part of the main controlled comparison in the latest manuscript.

Dataset reference:

https://doi.org/10.3390/sym13040706

---

## Main Results

### NEU-DET: Single Representations

Results on the frozen 288-image internal-test partition.

| Representation | Dimensions | Correct predictions | Accuracy (%) |
|---|---:|---:|---:|
| B-spline | 10 | 224/288 | 77.78 |
| Gradient | 3 | 241/288 | 83.68 |
| LBP | 54 | 283/288 | 98.26 |
| Haar wavelet | 18 | 284/288 | 98.61 |
| Initial SimCLR | 512 | 267/288 | 92.71 |
| Stronger SimCLR — Seed 0 | 512 | 287/288 | 99.65 |
| Stronger SimCLR — Seed 1 | 512 | 287/288 | 99.65 |
| Stronger SimCLR — Seed 2 | 512 | 287/288 | 99.65 |
| Frozen ImageNet ResNet-18 | 512 | 287/288 | 99.65 |

The 18-dimensional Haar wavelet descriptor achieves 98.61% accuracy without representation pretraining.

The stronger SimCLR configuration improves on the initial configuration by 20 correctly classified test images.

However, its three-image improvement over the Haar wavelet descriptor is not statistically significant under the reported paired comparison.

Frozen ImageNet features achieve the same observed test accuracy as the stronger SimCLR configuration.

### NEU-DET: Effect of Feature Fusion

The effect of fusion is measured as:

```text
Change in log-loss = Fused representation log-loss
                     − SimCLR-only log-loss
```

Negative values indicate an improvement.

The following values incorporate the separate NEU-DET numerical verification experiment.

| Added descriptor | Initial SimCLR: change in log-loss | 95% CI | Stronger SimCLR: mean change |
|---|---:|---|---:|
| B-spline | −0.057 | [−0.095, −0.023] | −0.0003 |
| Gradient | −0.082 | [−0.121, −0.049] | −0.0001 |
| Haar wavelet | −0.096 | [−0.153, −0.045] | −0.0006 |
| LBP | −0.112 | [−0.170, −0.060] | −0.0003 |

The initial SimCLR model has a regenerated log-loss of approximately 0.160.

Adding B-spline features reduces this to approximately 0.103, corresponding to a reduction of approximately 36%.

All four handcrafted descriptors improve the initial model's log-loss, with estimated reductions ranging from approximately 36% to 70%.

For the stronger configuration, the mean improvements are practically negligible according to the predefined operational margin of ±0.01 in log-loss.

#### Stronger SimCLR Fusion Confidence Intervals

| Added descriptor | Change in log-loss | 95% CI |
|---|---:|---|
| B-spline | −0.0003 | [−0.0011, 0.0001] |
| Gradient | −0.0001 | [−0.0005, 0.0002] |
| Haar wavelet | −0.0006 | [−0.0018, 0.0002] |
| LBP | −0.0003 | [−0.0071, 0.0060] |

#### Initial SimCLR Classification Counts

| Representation | Correct predictions |
|---|---:|
| Initial SimCLR | 267/288 |
| SimCLR + B-spline | 275/288 |
| SimCLR + Gradient | 278/288 |
| SimCLR + Haar wavelet | 280/288 |
| SimCLR + LBP | 285/288 |

These findings indicate that the usefulness of feature fusion depends on the quality of the underlying learned representation.

They do not establish that the handcrafted information is necessarily redundant within the learned representation.

### NEU-DET: Pretraining Budgets

| Epochs | Mean SimCLR log-loss | Correct predictions across 3 seeds |
|---:|---:|---|
| 25 | 0.0715 | 281, 283, 281 |
| 50 | 0.0759 | 282, 283, 282 |
| 100 | 0.0593 | 285, 284, 283 |
| 200 | 0.0113 | 287, 288, 286 |
| 300 | 0.0057 | 288, 288, 287 |

The 25-epoch log-loss uses the regenerated verification value. An earlier report gives 0.0716; both original and regenerated outputs should be retained for provenance.

The stronger configuration trained for only 25 epochs already performs substantially better in log-loss than the initial 50-epoch configuration.

This indicates that the initial model's limitations cannot be attributed solely to its number of training epochs.

For B-spline fusion, the predefined criterion for a decreasing benefit with increasing pretraining budget is not satisfied on NEU-DET.

---

## GC10-DET: Final Five-Fold Evaluation

Results are based on 3,316 defect crops from 465 inferred strip groups, using five test folds and three training seeds per fold for SimCLR.

| Representation | Macro-F1 | 95% confidence interval | Accuracy (%) |
|---|---:|---|---:|
| B-spline | 0.379 | [0.345, 0.411] | 36.8 |
| Gradient | 0.280 | [0.250, 0.310] | 32.8 |
| LBP | 0.501 | [0.450, 0.545] | 53.5 |
| Haar wavelet | 0.557 | [0.512, 0.593] | 62.7 |
| All handcrafted features | 0.644 | [0.591, 0.683] | 69.5 |
| Frozen ImageNet ResNet-18 | 0.776 | [0.741, 0.802] | 83.2 |
| SimCLR — 25 epochs | 0.656 | [0.618, 0.688] | 72.7 |
| SimCLR — 50 epochs | 0.712 | [0.674, 0.742] | 77.8 |
| SimCLR — 100 epochs | 0.747 | [0.710, 0.774] | 80.8 |
| SimCLR — 200 epochs | 0.763 | [0.725, 0.793] | 82.1 |
| SimCLR — 300 epochs | 0.767 | [0.731, 0.795] | 82.5 |

Confidence intervals are calculated using bootstrap resampling of whole inferred strip groups.

SimCLR exceeds the Haar wavelet baseline at every tested pretraining budget.

The smallest tested budget satisfying the predefined comparison criterion is 25 epochs.

However, SimCLR does not exceed the mean performance of frozen ImageNet features at any tested budget.

The differences between SimCLR and ImageNet at 200 and 300 epochs are not statistically clear. This does not establish equivalence.

DINOv2 and supervised fine-tuning are evaluated separately under the label-efficiency protocol.

### GC10-DET: B-Spline Feature Fusion

| Pretraining epochs | Change in log-loss | 95% confidence interval |
|---:|---:|---|
| 25 | +0.007 | [−0.021, 0.035] |
| 200 | +0.040 | [0.007, 0.073] |
| 300 | +0.034 | [0.008, 0.061] |

Positive changes indicate worse log-loss.

B-spline fusion provides no clear benefit at the shortest tested budget and increases log-loss at the 200- and 300-epoch budgets.

The estimated slope is:

```text
+0.009 log-loss per doubling of the pretraining budget
95% confidence interval: [0.003, 0.014]
```

The positive slope satisfies the predefined trend criterion.

However, this should not be interpreted as the disappearance of a statistically established initial benefit, because no such benefit was demonstrated at 25 epochs.

B-spline fusion does not clearly change macro-F1 at any tested GC10-DET budget.

### GC10-DET: Haar Wavelet Fusion

Haar wavelet features reduce SimCLR log-loss at 25 epochs:

```text
Change in log-loss: −0.153
95% confidence interval: [−0.230, −0.075]
```

At 300 epochs, the estimated change is:

```text
Change in log-loss: −0.013
95% confidence interval: [−0.037, 0.013]
```

This provides evidence that the benefit of wavelet fusion diminishes with increasing pretraining budgets.

Not all descriptors follow this pattern. LBP retains a small estimated log-loss benefit at 300 epochs.

---

## GC10-DET: Label Efficiency and Stronger Baselines

The following table combines the label-efficiency results from Experiments 21, 22 and 23.

All fixed representations use the same class-balanced logistic regression classifier with `C = 1`.

The fine-tuned ImageNet network is trained end to end.

### Macro-F1 by Available Class Labels

| Representation | 5% | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|
| Haar wavelet | 0.479 | 0.506 | 0.540 | 0.562 | 0.574 |
| All handcrafted features | 0.500 | 0.546 | 0.605 | 0.636 | 0.649 |
| Frozen ImageNet | 0.627 | 0.665 | 0.729 | 0.754 | 0.768 |
| SimCLR — 100 epochs | 0.650 | 0.675 | 0.706 | 0.722 | 0.739 |
| Haar + SimCLR — 100 epochs | 0.648 | 0.672 | 0.711 | 0.732 | 0.746 |
| SimCLR — 300 epochs | 0.685 | 0.711 | 0.740 | 0.755 | 0.763 |
| Haar + SimCLR — 300 epochs | 0.680 | 0.709 | 0.743 | 0.760 | 0.770 |
| Frozen DINOv2-small | **0.704** | **0.741** | **0.796** | 0.809 | 0.803 |
| Fine-tuned ImageNet ResNet-18 | 0.667 | 0.722 | 0.784 | **0.819** | **0.839** |

Bold values indicate the highest observed mean macro-F1 at each label fraction, rather than statistically demonstrated superiority over every other method.

The results at 100% labels differ slightly from the main Experiment 20 evaluation because the fixed-classifier protocol replaces validation-based classifier selection.

### Statistical Comparisons

The following table reports paired differences in macro-F1:

```text
Difference = SimCLR (300 epochs) − Comparator
```

Positive values favour SimCLR.

| Labels | Frozen ImageNet | Frozen DINOv2 | Fine-tuned ImageNet |
|---|---|---|---|
| 5% | +0.058 [0.020, 0.101] | −0.019 [−0.049, 0.013] | +0.018 [−0.022, 0.060] |
| 10% | +0.045 [0.004, 0.089] | −0.030 [−0.067, 0.007] | −0.011 [−0.057, 0.038] |
| 25% | +0.012 | −0.055 [−0.084, −0.027] | −0.044 [−0.083, −0.005] |
| 50% | +0.001 | −0.054 [−0.080, −0.028] | −0.064 [−0.102, −0.029] |
| 100% | −0.005 | −0.040 [−0.069, −0.010] | −0.076 [−0.117, −0.038] |

The primary comparisons at 5% and 10% label availability use Bonferroni-adjusted 98.75% confidence intervals.

Experiment 21 uses a separate four-contrast family covering comparisons against frozen ImageNet and Haar wavelet features.

Experiments 22 and 23 share a four-contrast family covering comparisons against DINOv2 and supervised fine-tuning at 5% and 10%.

The remaining intervals are secondary 95% confidence intervals.

Confidence intervals for the frozen ImageNet comparisons at 25–100% are not reproduced in this README.

### Interpretation

- SimCLR trained for 300 epochs exceeds frozen ImageNet features when only 5% of the class labels are available.

- The advantage at 10% label availability is less robust under additional uncertainty analyses.

- Neither frozen DINOv2 nor supervised ImageNet fine-tuning is clearly different from SimCLR at 5% and 10% label availability under the planned comparisons.

- Secondary comparisons favour both DINOv2 and supervised fine-tuning over SimCLR at 25%, 50% and 100% label availability.

- Frozen DINOv2 achieves the highest observed mean macro-F1 at 5%, 10% and 25% label availability.

- Supervised fine-tuning achieves the highest observed mean macro-F1 at 50% and 100% label availability.

- The absence of a statistically clear difference does not establish equivalence or non-inferiority.

- No direct paired significance comparison between DINOv2 and supervised fine-tuning is reported here. Their relative ranking is descriptive.

The results suggest that the advantage of domain-specific self-supervised pretraining over a frozen ImageNet baseline does not necessarily extend to stronger pretrained alternatives.

---

## Earlier Exploratory Results on X-SDD

| Representation | Test accuracy (%) |
|---|---:|
| B-spline | 67.16 |
| Initial SimCLR | 84.13 |
| LBP | 87.82 |
| Frozen ImageNet ResNet-18 | 98.15 |

These results are based on a single exploratory test partition.

The stronger SimCLR configuration and Haar wavelet descriptor were not evaluated on X-SDD.

These historical results should not be interpreted as independent confirmation of the latest manuscript's conclusions.

---

## Calibration Analysis

The final GC10-DET evaluation additionally investigates probability calibration.

| Representation | Brier score | Expected calibration error |
|---|---:|---:|
| SimCLR — 25 epochs | 0.402 | 0.117 |
| SimCLR — 300 epochs | 0.283 | 0.098 |
| Frozen ImageNet ResNet-18 | 0.279 | 0.091 |

Lower values are preferable for both metrics.

Longer SimCLR pretraining improves the Brier score, although the expected calibration error changes relatively little beyond 50 epochs.

No post-hoc probability recalibration was performed.

---

## Computational Cost

SimCLR experiments were conducted using an NVIDIA Tesla T4 GPU in Google Colab.

### NEU-DET Pretraining Time

| Configuration | Epochs | Augmentation device | Approximate time |
|---|---:|---|---|
| Initial | 50 | CPU | 56 min (estimated) |
| Stronger | 300 | CPU | 4 hours |
| Stronger | 25 | GPU | 1.1 min |
| Stronger | 50 | GPU | 2.3 min |
| Stronger | 100 | GPU | 4.6 min |
| Stronger | 200 | GPU | 9.2 min |
| Stronger | 300 | GPU | 13.8 min |

Moving image augmentation from the CPU to the GPU substantially reduces pretraining time.

### GC10-DET Pretraining Time

| Epochs | Approximate time per run |
|---|---:|
| 25 | 2 min |
| 100 | 8 min |
| 300 | 25 min |

### Handcrafted Feature Extraction on NEU-DET

| Descriptor | Approximate extraction time per image |
|---|---|
| Haar wavelet | 2 ms |
| Gradient | 2 ms |
| LBP | 85 ms |
| B-spline | 80 ms median; 626 ms mean |

These measurements are indicative and were obtained under different execution conditions.

DINOv2 feature extraction and supervised fine-tuning times were not measured in the reported study.

The reported timings do not constitute a complete end-to-end comparison of training, inference, annotation or industrial deployment costs.

---

## Principal Findings

### 1. Simple handcrafted descriptors remain competitive

On NEU-DET, Haar wavelet features achieve 98.6% accuracy using only 18 dimensions and without representation pretraining.

### 2. The strength of the baseline matters

Handcrafted feature fusion provides substantial benefits to the initial SimCLR configuration but almost no benefit to the stronger configuration on NEU-DET.

### 3. B-spline fusion is not consistently beneficial

B-spline features improve the initial SimCLR model, but the improvement becomes negligible with stronger training on NEU-DET.

On GC10-DET, they worsen log-loss at longer pretraining budgets.

### 4. Dataset difficulty influences representation selection

SimCLR substantially exceeds handcrafted baselines on GC10-DET, whereas NEU-DET is close to saturation for several representations.

### 5. Pretrained networks are essential baselines

Domain-specific SimCLR pretraining does not outperform the mean performance of frozen ImageNet features at any tested GC10-DET pretraining budget when all labels and validation-selected classifiers are used.

### 6. Label availability influences model selection

Frozen DINOv2 gives the highest observed macro-F1 at 5–25% label availability, while supervised fine-tuning gives the highest observed macro-F1 at 50–100%.

SimCLR does not demonstrate a statistically supported advantage over either stronger baseline at the two lowest label fractions.

### 7. Fusion improvement does not automatically establish complementarity

An improvement over a weak learned representation is insufficient evidence that handcrafted features contain information unavailable to a stronger representation.

### 8. Evaluation design matters

Group-disjoint data partitions, repeated training seeds and statistical uncertainty estimates provide a more informative assessment than a single randomly partitioned benchmark.

---

## Practical Recommendations

For steel surface inspection and related industrial classification tasks:

1. Establish simple handcrafted baselines using Haar wavelet or LBP descriptors.

2. Evaluate frozen ImageNet-pretrained representations.

3. Evaluate modern frozen self-supervised models such as DINOv2.

4. Evaluate supervised fine-tuning using the available labelled images.

5. Consider additional domain-specific self-supervised pretraining when strong pretrained alternatives leave meaningful classification errors and substantial unlabelled data are available.

6. Evaluate multiple pretraining settings before concluding that handcrafted feature fusion improves a learned representation.

7. Split manufacturing images by verified strip or coil groups rather than randomly separating closely related frames.

8. Report class-wise performance, uncertainty estimates and calibration when classification outputs support industrial decisions.

These recommendations are based on the evaluated datasets and configurations rather than a universal claim about all self-supervised learning methods.

---

## Experimental History

| Experiment | Description |
|---|---|
| 11 | EAMSC-BS feature extraction and geometric analysis |
| 12 | Unified B-spline and SimCLR representation comparison |
| 13 | Statistical validation and feature ablation |
| 14 | Fusion, repeated splits, limited-label experiments, baseline comparisons and timing |
| 15 | Fusion controls and earlier exploratory X-SDD evaluation |
| 16 | Stronger SimCLR configuration with three training seeds |
| 17 | NEU-DET pretraining-budget evaluation |
| 18 | Initial group-disjoint GC10-DET evaluation |
| 19 | Extended GC10-DET evaluation with three seeds per fold |
| 20 | Final five-fold GC10-DET evaluation with calibration and sensitivity analyses |
| 21 | GC10-DET class-label-efficiency evaluation |
| 22 | Frozen DINOv2 benchmark |
| 23 | Supervised ImageNet fine-tuning benchmark |
| Separate NEU verification | Regeneration and reconciliation of selected NEU-DET numerical results |

Experiments 11–15 document the earlier development of the project.

Experiments 16–20 support the controlled comparison of handcrafted and self-supervised representations.

Experiments 21–23 provide the comprehensive class-label-efficiency comparison, including the additional pretrained baselines.

The separate NEU-DET verification notebook is:

```text
Experiment_22_verify_unsourced.ipynb
```

This notebook should not be confused with Experiment 22, which evaluates DINOv2.

---

## Repository Organisation

The project materials are organised around the following structure.

```text
MetalDefectSSL-Benchmark/
│
├── notebooks/
│   ├── paper/
│   │   └── Research experiment notebooks
│   └── archive/
│       └── Earlier METALYX development notebooks
│
├── src/
│   └── eamsc_bs/
│       └── Earlier handcrafted feature implementation
│
├── scripts/
│   └── Feature extraction and statistical analysis
│
├── datasets/
│   ├── NEU-DET/
│   └── README.md
│
├── splits/
│   └── Dataset partition definitions
│
├── results/
│   └── Experimental reports, predictions and run logs
│
├── docs/
│   └── Manuscript-to-experiment traceability
│
├── config.py
├── requirements.txt
├── CITATION.cff
└── README.md
```

This structure describes the intended organisation of the research materials. Individual files and supplementary archives may require synchronisation.

Earlier development notebooks are retained for transparency and research provenance.

The latest manuscript supersedes earlier manuscript-specific interpretations of EAMSC-BS and feature fusion.

---

## Experimental Result Archives

The reproduction package includes or is intended to include the following experiment archives:

```text
Experiment_14_results.zip
Experiment_15_results.zip
Experiment_16_results.zip
Experiment_17_results.zip
Experiment_18_results.zip
Experiment_19_results.zip
Experiment_20_results.zip
Experiment_21_results.zip
Experiment_22_results.zip
Experiment_23_results.zip
Experiment_22_verify.zip
```

Archive filenames may include timestamp suffixes or other identifiers generated during Google Drive export.

Depending on the experiment, these archives contain:

- Classification result tables.
- Per-image or per-crop predictions.
- Stored class probabilities or logits.
- Statistical comparisons.
- Pretraining loss histories.
- Bootstrap confidence intervals.
- Dataset and fold manifests.
- Locked experimental configurations.
- Computational cost reports.
- Calibration results.
- Run logs.
- Supporting figures.

The listed archive names describe the expected reproduction materials and do not establish that every archive has already been uploaded to the public repository.

### Key Result Files

| Experiment | File | Purpose |
|---|---|---|
| 16 | `reports/results_all_arms.csv` | Stronger SimCLR comparisons |
| 16 | `reports/summary_across_seeds.csv` | Summary across training seeds |
| 17 | `reports/accuracy_by_arm.csv` | NEU-DET accuracy by budget |
| 17 | `reports/logloss_curve.csv` | NEU-DET feature-fusion effects |
| 17 | `reports/logloss_trend.csv` | Fusion trend analysis |
| 17 | `reports/pretraining_cost.csv` | NEU-DET pretraining time |
| 18 | `reports/crops_and_folds.csv` | GC10-DET crop and fold manifest |
| 19 | `reports/macro_f1.csv` | Intermediate three-fold results |
| 19 | `reports/logloss_slope.csv` | Intermediate fusion trend analysis |
| 20 | `SUMMARY.txt` | Final GC10-DET experiment summary |
| 20 | `reports/macro_f1.csv` | Final five-fold classification results |
| 20 | `reports/claims.csv` | Statistical comparisons |
| 20 | `reports/calibration.csv` | Calibration analysis |
| 20 | `reports/recall_by_class.csv` | Class-wise recall |
| 20 | `reports/predictions.csv` | Final prediction records |
| 20 | `reports/pretraining_cost.csv` | GC10-DET pretraining time |
| 20 | `logs/folds.json` | Recorded fold definitions |
| 20 | `logs/locked_configuration.json` | Experimental configuration |
| 21 | Label-efficiency reports and prediction records | Original label-efficiency results |
| 22 | `reports/macro_f1.csv` | DINOv2 classification results |
| 22 | `reports/differences.csv` | DINOv2 paired comparisons |
| 22 | `reports/recall_by_class.csv` | DINOv2 class-wise recall |
| 23 | `reports/macro_f1.csv` | Fine-tuned ImageNet results |
| 23 | `reports/differences.csv` | Fine-tuning paired comparisons |
| 23 | `reports/recall_by_class.csv` | Fine-tuning class-wise recall |
| NEU verification | `logloss_checks.csv` | Regenerated log-loss statistics |
| NEU verification | `initial_counts.csv` | Initial model and fusion classification counts |
| NEU verification | `ten_splits.csv` | Repeated-split statistics |

File paths are relative to the contents of the respective experiment archives.

Use Experiment 20 for the validation-selected full-label GC10-DET benchmark.

Use Experiments 21–23 for the class-label-efficiency benchmark.

The separate NEU-DET verification archive contains regenerated downstream results based on stored representations.

---

## Numerical Verification and Research Provenance

A separate verification experiment regenerates selected NEU-DET results from stored feature arrays.

The verification notebook:

- Checks image filename alignment.
- Checks for conflicting feature caches.
- Recomputes fixed-classifier log-loss.
- Recomputes paired bootstrap confidence intervals.
- Regenerates initial SimCLR fusion classification counts.
- Recalculates selected repeated-split accuracy statistics.

The regenerated numerical values include:

| Measurement | Earlier report | Regenerated value |
|---|---:|---:|
| Initial SimCLR log-loss | 0.161 | 0.160 |
| B-spline fusion change | −0.058 | −0.057 |
| Gradient fusion change | −0.084 | −0.082 |
| Haar fusion change | −0.098 | −0.096 |
| LBP fusion change | −0.114 | −0.112 |
| SimCLR + Haar correct predictions | 281 | 280 |
| LBP standalone log-loss | 0.092 | 0.093 |
| 25-epoch SimCLR log-loss | 0.0716 | 0.0715 |

These small numerical differences do not alter the central scientific conclusions.

Both earlier and regenerated outputs should be retained to preserve research provenance.

The verification experiment regenerates selected downstream metrics from saved representations. It does not independently reproduce the original encoder training.

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/r-pranav-git/MetalDefectSSL-Benchmark.git
cd MetalDefectSSL-Benchmark
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

The experiments primarily use:

- Python
- PyTorch
- torchvision
- Transformers, where required
- NumPy
- SciPy
- pandas
- OpenCV
- scikit-learn
- scikit-image
- PyWavelets
- Matplotlib
- Jupyter Notebook
- Google Colab

GPU acceleration is recommended for SimCLR pretraining and supervised fine-tuning.

The separate NEU-DET numerical verification can be performed using a CPU, provided the required stored representations are available.

### Windows Users

Some dataset and experiment paths may exceed the default Windows path-length limit.

Git long-path support can be enabled before cloning:

```bash
git config --global core.longpaths true
```

---

## Reproducing the Experiments

The experiments were primarily executed using Google Colab.

Earlier notebooks expect a Google Drive project directory:

```text
MyDrive/METALYX 2.0/
```

To reproduce the experiments in another environment:

1. Install the required dependencies.
2. Obtain the datasets from their respective sources.
3. Restore the frozen NEU-DET partition.
4. Verify its split manifest.
5. Restore the recorded GC10-DET crop definitions and group-disjoint fold assignments.
6. Restore the class ordering and labelled-subset definitions.
7. Configure dataset, cache and output paths in the relevant notebooks.
8. Restore any required feature caches and intermediate experiment outputs.
9. Execute the relevant notebooks using their recorded configurations.
10. Compare the generated outputs against the saved experimental reports.

### Recommended Experiment Order

```text
Earlier project development:

11 → 12 → 13 → 14 → 15

Stronger representation and budget evaluation:

16 → 17

GC10-DET evaluation and extensions:

18 → 19 → 20

Class-label-efficiency evaluation:

20 → 21

Additional pretrained baselines:

21 → 22 (Frozen DINOv2)
21 → 23 (Supervised fine-tuning)

Separate NEU-DET verification:

16 + 17 + initial feature caches
    ↓
Experiment_22_verify_unsourced.ipynb
```

The later GC10-DET experiments build upon saved configurations and outputs from earlier stages.

Independent reproduction may require intermediate checkpoints, feature caches and supplementary statistical analysis scripts in addition to the notebooks.

---

## Reproducibility Checklist

Complete public reproducibility requires the following materials to be available:

- [ ] Experiment notebooks.
- [ ] Experiment result archives.
- [ ] Frozen NEU-DET split manifest.
- [ ] GC10-DET crop definitions and ground-truth labels.
- [ ] GC10-DET inferred strip identifiers.
- [ ] GC10-DET fold assignments.
- [ ] Labelled-subset manifests or deterministic generation code.
- [ ] Per-image and per-crop predictions.
- [ ] Recorded class ordering.
- [ ] Locked experimental configurations.
- [ ] Statistical analysis scripts.
- [ ] Supporting sensitivity-analysis results.
- [ ] Software dependency information.
- [ ] Input feature-cache hashes.
- [ ] Manuscript-to-result traceability documentation.
- [ ] Separate NEU-DET verification archive.

The availability of these materials should be confirmed before claiming complete independent reproducibility.

---

## Statistical Evaluation

The study uses the following evaluation methods:

- Accuracy.
- Macro-averaged F1 score.
- Class-wise recall.
- Multiclass log-loss.
- Wilson 95% confidence intervals.
- Exact McNemar tests.
- Holm multiple-comparison correction.
- Paired bootstrap confidence intervals.
- Bonferroni-adjusted confidence intervals.
- Group-level bootstrap resampling.
- Seed-resampling sensitivity analysis.
- Labelled-subset sensitivity analysis.
- Multiclass Brier score.
- Expected calibration error.

The main GC10-DET confidence intervals are conditional on the recorded data partitions and trained models.

The overlapping training partitions in the five-fold evaluation mean that the folds are not independent experimental replications.

Locked configuration files provide local records of experimental decisions and are not independently timestamped preregistrations.

---

## Limitations

The main limitations of the study include:

- NEU-DET is a small and nearly saturated benchmark.

- The NEU-DET test partition was used during earlier project development.

- Some descriptor choices and supplementary analyses were informed by earlier results.

- The initial and stronger SimCLR configurations differ in multiple hyperparameters.

- The training-budget comparison includes budget-specific learning-rate schedules.

- GC10-DET fold extensions were performed after earlier results were available.

- The five GC10-DET training partitions overlap.

- GC10-DET group identifiers are inferred from filenames, and their correspondence to physical steel strips has not been independently confirmed.

- GC10-DET crop preparation requires existing bounding-box annotations.

- The class-label-efficiency and additional pretrained baseline analyses cover GC10-DET only.

- Class-stratified labelled subsets assume that at least a small number of examples from each defect class can be obtained.

- DINOv2 and supervised fine-tuning were added after the initial label-efficiency results were known, although their respective configurations were locked before their own results.

- DINOv2 differs from SimCLR in architecture, pretraining objective and pretraining dataset scale.

- Supervised fine-tuning uses a different training and seed protocol from SimCLR.

- No direct paired statistical comparison between DINOv2 and supervised fine-tuning is established in the reported analysis.

- Only SimCLR with a ResNet-18 encoder is pretrained on steel in this study.

- The study addresses classification of defect images and annotated crops, not end-to-end defect localisation.

- Complete pipeline, annotation, inference and industrial deployment costs were not measured.

- The observed reductions in fusion benefit do not directly establish representational redundancy.

These limitations should be considered when interpreting the findings and applying them to other industrial datasets.

---

## Data and Code Availability

The NEU-DET and GC10-DET datasets are available from their respective originators or referenced public distributions.

X-SDD materials relate to earlier exploratory project development.

This repository serves as the accompanying research resource for:

- Experimental notebooks.
- Supporting implementation code.
- Dataset partition definitions.
- Experimental result tables.
- Predictions and statistical analyses.
- Experimental configurations.
- Run logs.
- Reproducibility documentation.

Large intermediate feature arrays, model checkpoints and additional reproduction materials may be requested from the corresponding author, subject to availability and applicable dataset terms.

Files not yet synchronised with the public repository should be identified explicitly rather than described as already publicly available.

---

## Use of Artificial Intelligence Tools

Claude (Anthropic) was used to assist with writing and checking experimental code, statistical analyses, analyses of stored features and predictions, literature searches and initial manuscript preparation.

ChatGPT (OpenAI) assisted with manuscript and README revision, cross-checking reported numerical values against supplied result archives and preparing revised figures.

The human authors are responsible for reviewing the implementation, verifying the experimental results, interpreting the findings and ensuring the accuracy and integrity of the research.

AI tools are not listed as academic authors.

GitHub contributor attribution reflects software-development activity and does not constitute academic authorship.

---

## Authors

- **Kanchi K Sen**
- **R Pranav** — Corresponding author
- **Patrick Davis Jerry**
- **Nadera Beevi S** — Research supervisor

### Affiliation

Department of Master of Computer Applications  
TKM College of Engineering  
Affiliated to APJ Abdul Kalam Technological University  
Kollam, Kerala, India

### Correspondence

**R Pranav**

Email: 2507@tkmce.ac.in

---

## Acknowledgements

The authors thank the Department of Master of Computer Applications, TKM College of Engineering, Kollam, for providing facilities and support for this research.

---

## Funding

No funding was received for conducting this study.

---

## Competing Interests

The authors declare no competing interests relevant to the content of this study.

---

## Ethics Approval

Not applicable.

The study involved no human participants or animals.

---

## Licence

A software licence has not yet been selected.

Until an explicit `LICENSE` file is added, the repository's original code and research materials remain subject to applicable copyright restrictions.

The datasets retain their respective originators' ownership, licensing conditions and usage terms.

---

## Citation

If you use this repository or its accompanying research materials, please cite the manuscript.

```bibtex
@unpublished{sen2027metaldefectssl,
  author = {Sen, Kanchi K and Pranav, R and Jerry, Patrick Davis and Beevi S, Nadera},
  title = {When does self-supervised pretraining pay off? A controlled comparison with handcrafted features for steel surface defect classification},
  year = {2027},
  note = {Unpublished manuscript, January 2027 revision},
  url = {https://github.com/r-pranav-git/MetalDefectSSL-Benchmark}
}
```

The citation will be updated with official publication details and a DOI if the manuscript is accepted and published.

---

## References

1. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. Proceedings of the International Conference on Machine Learning.

   https://proceedings.mlr.press/v119/chen20j.html

2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.

   https://doi.org/10.1109/CVPR.2016.90

3. Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision. Transactions on Machine Learning Research.

   https://arxiv.org/abs/2304.07193

4. Song, K., & Yan, Y. (2013). A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects. Applied Surface Science, 285, 858–864.

   https://doi.org/10.1016/j.apsusc.2013.09.002

5. Lv, X., Duan, F., Jiang, J.-J., Fu, X., & Gan, L. (2020). Deep metallic surface defect detection: The new benchmark and detection network. Sensors, 20(6), 1562.

   https://doi.org/10.3390/s20061562

6. Belila, D., Khaldi, B., & Aiadi, O. (2024). Wavelet texture descriptor for steel surface defect classification. Materials, 17(23), 5873.

   https://doi.org/10.3390/ma17235873

7. de Boor, C. (2001). A practical guide to splines. Springer.

8. Feng, X., Gao, X., & Luo, L. (2021). X-SDD: A new benchmark for hot rolled steel strip surface defects detection. Symmetry, 13(4), 706.

   https://doi.org/10.3390/sym13040706

9. Nanni, L., Ghidoni, S., & Brahnam, S. (2017). Handcrafted vs. non-handcrafted features for computer vision classification. Pattern Recognition, 71, 158–172.

   https://doi.org/10.1016/j.patcog.2017.05.025

10. Lema, D.G., Sánchez-González, L., Usamentiaga, R., & dela Calle, F.J. (2026). Benchmarking deep learning models for surface defect detection: A reproducible and statistically-rigorous approach. Journal of Intelligent Manufacturing, 37, 3001–3018.

    https://doi.org/10.1007/s10845-025-02672-8

For the complete bibliography, refer to the accompanying research manuscript.

---

**MetalDefectSSL-Benchmark | METALYX Research Project | TKM College of Engineering, Kollam, India**
