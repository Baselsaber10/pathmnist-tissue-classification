# PathMNIST+ Tissue Classification

Deep learning classification of colorectal cancer histology patches (H&E) into 9 tissue
types, with a focus on **generalization to an independent patient cohort**. The project runs
a sequence of controlled experiments (model capacity, ImageNet pretraining, input resolution,
stain augmentation), then analyses the remaining errors with confidence analysis, Grad-CAM
and t-SNE, and packages the best model as an interactive Gradio demo.

**Course:** AIS412  
**Author:** Basel Saber

**Best model:** ResNet-18 (ImageNet-pretrained) at 128×128 with geometric + HED stain
augmentation — **95.2% accuracy, 93.7% balanced accuracy, 0.996 macro AUC** on the
independent test cohort, above the best result reported in the MedMNIST v2 benchmark for
PathMNIST (ACC 0.911, AUC 0.990).

![Test performance across experiments](assets/results_overview.png)

---

## Problem and data

A pathology slide of a colorectal tumour contains many tissue types besides the tumour itself.
Classifying small patches of the slide produces a tissue map — where the tumour, stroma,
lymphocytes and normal mucosa are — which is a building block for computational pathology
(locating the tumour, measuring tumour–stroma ratio or immune infiltration). The model maps
tissue types; it does not diagnose.

| Class | Tissue | Class | Tissue |
|---|---|---|---|
| ADI | Adipose tissue | MUS | Smooth muscle |
| BACK | Background | NORM | Normal colon mucosa |
| DEB | Debris / necrosis | STR | Cancer-associated stroma |
| LYM | Lymphocytes | TUM | Colorectal adenocarcinoma epithelium |
| MUC | Mucus | | |

**Dataset:** [PathMNIST+ (MedMNIST+)](https://medmnist.com/) — 107,180 H&E patches available
at 28, 64, 128 and 224 px.

| Split | Source | Patches |
|---|---|---|
| Train / validation | NCT-CRC-HE-100K (stratified 90/10 split) | 89,996 / 10,004 |
| Test | CRC-VAL-HE-7K — **different patients** | 7,180 |

Because validation comes from the same source as training while the test set is a separate
cohort, the gap between validation and test accuracy directly measures the domain shift.

![Train vs test patches per class](assets/01_train_vs_test_samples.jpg)

---

## Results

All models use the same recipe (AdamW, lr 1e-3, weight decay 1e-4, cosine schedule,
15 epochs, batch 256, mixed precision, best epoch selected on validation). Each comparison
changes one factor at a time. Test metrics are computed once, on the independent cohort.

| # | Experiment | Params | Val acc | Test acc | Balanced acc | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| 02 | Baseline CNN, 64 px | 0.29M | 0.9962 | 0.8937 | 0.8712 | 0.8667 | 0.9824 |
| 03 | ResNet-18 from scratch, 64 px | 11.2M | 0.9876 | 0.9028 | 0.8671 | 0.8649 | 0.9870 |
| 03 | ResNet-18 ImageNet, 64 px | 11.2M | 0.9893 | 0.9308 | 0.9072 | 0.9049 | 0.9954 |
| 04 | ResNet-18 ImageNet, 28 px | 11.2M | 0.9657 | 0.8515 | 0.8183 | 0.8114 | 0.9751 |
| 04 | ResNet-18 ImageNet, 128 px | 11.2M | 0.9969 | 0.9492 | 0.9315 | 0.9317 | 0.9973 |
| 05 | + geometric augmentation, 128 px | 11.2M | 0.9983 | 0.9426 | 0.9281 | 0.9268 | 0.9957 |
| 05 | **+ geometric + HED stain augmentation, 128 px** | 11.2M | 0.9959 | **0.9521** | **0.9371** | **0.9353** | 0.9964 |
| 05 | + geometric + grayscale, 128 px | 11.2M | 0.9921 | 0.9148 | 0.8968 | 0.8837 | 0.9920 |

---

## Key findings

**1. There is a strong domain shift, and it is morphological rather than colour-based.**
The baseline reaches 99.6% on validation but 89.4% on the test cohort. The classes with the
largest train/test colour difference (BACK, DEB) lost almost no recall, while the classes with
the smallest colour difference lost the most (STR −53 points, MUS −21 points).

**2. Pretraining matters; capacity alone does not.** ResNet-18 from scratch (39× more
parameters than the baseline) gives no meaningful gain and overfits. The same architecture
initialized with ImageNet weights improves balanced accuracy by 4 points and raises STR recall
from 0.46 to 0.71.

![Test recall per class: baseline vs ResNet-18 scratch vs ImageNet](assets/03_recall_per_class_pretraining.jpg)

**3. Validation accuracy does not rank models correctly under domain shift.** The baseline
has the highest validation accuracy and the weakest test performance; geometric augmentation
has the highest validation accuracy of all runs but does not improve the test result.

**4. Resolution helps, with diminishing returns — and confirms a hypothesis.** 28 → 64 px adds
8.9 points of balanced accuracy, 64 → 128 px another 2.4, while training time doubles at each
step. At 64 px, ResNet-18 confused LYM with DEB; we hypothesized that its aggressive
downsampling loses fine nuclear detail. At 128 px LYM recall rises from 0.855 to 0.951 and DEB
from 0.894 to 0.965, confirming it.

![Performance vs resolution](assets/04_resolution_vs_performance.jpg)

**5. Stain augmentation fixes colour errors but not MUS/STR.** HED stain jitter brings DEB to
0.997 and LYM to 0.992, and every class except MUS and STR above 97% recall. Removing colour
(grayscale) costs 3 points: colour carries real information. MUS and STR trade off against each
other across all augmentation settings — augmentation moves the decision boundary rather than
separating the two classes.

![Augmentation: recall per class and confusion matrix](assets/05_augmentation_recall_confusion.jpg)

**6. The model mostly knows when it is uncertain.** Referring the least confident 10% of
patches to a pathologist removes 67% of the errors (98.3% accuracy on the remaining 90%);
referring 20% removes 85% (99.1%). A small group of errors is confidently wrong and cannot be
caught by a threshold.

![Confidence and accuracy vs coverage](assets/06_confidence_coverage.jpg)

**7. Errors are concentrated in a few groups of similar patches.** MUS↔STR accounts for 51% of
the 344 test errors. The confidently wrong STR patches are dense, parallel spindle-cell tissue
with a strongly violet stain — visually closer to training MUS than to training STR. In feature
space (t-SNE), training MUS and STR are well separated, while many test samples lie between
them, and the misclassified ones form a few tight clusters — consistent with errors coming from
a small number of slides (PathMNIST provides no slide IDs to confirm this).

![MUS and STR in feature space](assets/06_tsne_mus_str.jpg)

**8. The model attends to meaningful structures.** Grad-CAM highlights crowded tumour
epithelium for TUM, goblet cells for NORM and dense nuclei for LYM; TUM→NORM errors focus on
goblet-cell-like or mucin-containing regions, suggesting patches at a tumour/normal boundary.

![Grad-CAM examples](assets/06_gradcam.jpg)

---

## Demo

`notebooks/07_demo.ipynb` packages the best model as a Gradio app ([`demo/app.py`](demo/app.py)):
upload an H&E patch or pick a test-set example to see the class probabilities, a Grad-CAM
heatmap, and a triage flag — patches below 0.98 confidence are marked for referral to a
pathologist (on the test set, this threshold covers ~90% of patches at ~98.3% accuracy).
See [`demo/README.md`](demo/README.md) to run it. For research and education only — not for
clinical use.

---

## Repository structure

```
├── notebooks/
│   ├── 00_download_data.ipynb        # download PathMNIST+ (28/64/128 px) to a Drive cache
│   ├── 01_data_exploration.ipynb     # class balance, appearance, train/test colour shift
│   ├── 02_baseline_cnn.ipynb         # small CNN from scratch (reference point)
│   ├── 03_transfer_learning.ipynb    # ResNet-18 scratch vs ImageNet
│   ├── 04_resolution_study.ipynb     # 28 / 64 / 128 px
│   ├── 05_augmentation.ipynb         # geometric, HED stain jitter, grayscale
│   ├── 06_error_analysis.ipynb       # errors, confidence, Grad-CAM, t-SNE
│   └── 07_demo.ipynb                 # Gradio demo
├── demo/                             # Gradio app
├── assets/                           # figures used in this README
├── requirements.txt
└── README.md
```

## Reproducing

The notebooks run on Google Colab (T4 GPU for notebooks 02–05, CPU is enough for 00, 01, 06
inference and 07).

1. Run `00_download_data.ipynb` once to download the data into a Google Drive cache.
2. Run notebooks 01–07 in order. Each training notebook saves its checkpoint and a JSON file
   of metrics to Drive; model weights are not stored in this repository.
3. Seed 42 is fixed throughout; results may still vary slightly between GPU runs.

## Limitations and future work

- Each configuration was trained once with a single seed; differences below ~1 point should be
  read with caution.
- PathMNIST has no slide or patient IDs, so slide-level effects cannot be analysed directly.
- 224 px was not run (storage/RAM limits on free Colab; the 64 → 128 gain suggests a small
  further improvement).
- Next steps: ResNet-50 at 128 px under the same recipe; histopathology foundation models
  pretrained on tissue rather than ImageNet; training data from more slides and labs, which is
  the most likely fix for the MUS/STR confusion.

## References

- Yang, J. et al. MedMNIST v2 — a large-scale lightweight benchmark for 2D and 3D biomedical
  image classification. *Scientific Data* 10, 41 (2023).
- Kather, J. N. et al. Predicting survival from colorectal cancer histology slides using deep
  learning: a retrospective multicenter study. *PLOS Medicine* 16(1), e1002730 (2019).
- Kather, J. N., Halama, N. & Marx, A. 100,000 histological images of human colorectal cancer
  and healthy tissue. Zenodo (2018), doi:10.5281/zenodo.1214456.
- He, K. et al. Deep residual learning for image recognition. *CVPR* (2016).
- Ruifrok, A. C. & Johnston, D. A. Quantification of histochemical staining by color
  deconvolution. *Analytical and Quantitative Cytology and Histology* 23(4), 291–299 (2001).
- Tellez, D. et al. Quantifying the effects of data augmentation and stain color normalization
  in convolutional neural networks for computational pathology. *Medical Image Analysis* 58,
  101544 (2019).
- Selvaraju, R. R. et al. Grad-CAM: visual explanations from deep networks via gradient-based
  localization. *ICCV* (2017).
