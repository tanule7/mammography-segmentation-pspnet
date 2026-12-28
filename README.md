# Mammography Mass Segmentation with PSPNet

An academic deep learning project for pixel-level segmentation of breast masses in full-field digital mammograms, using PSPNet with an ImageNet-pretrained ResNet-34 encoder. The project focuses on medical image preprocessing, class imbalance, patient-level separation and experimental model evaluation.

## Overview

The task is **binary semantic segmentation**: the model estimates whether each pixel belongs to an annotated mass or the background. It does not classify lesions as malignant or benign.

**Stack:** Python · PyTorch · segmentation-models-pytorch · OpenCV · pydicom · Albumentations · Google Colab

## Methodology

1. Read DICOM mammograms and match XML annotations by image ID.
2. Rasterize polygon annotations labeled `Mass` into binary masks.
3. Group images by case hash and split cases into disjoint training, validation and test sets to limit data leakage.
4. Standardize laterality, crop the leftmost 30% of the image, resize images and masks to 1024 × 584, and apply 1st–99th percentile intensity normalization.
5. Use CLAHE on training images (probability 0.8), replicate grayscale into three channels, and use weighted random sampling to address class imbalance.
6. Train PSPNet with a ResNet-34 encoder and one output channel, AdamW, and ReduceLROnPlateau.

The primary objective is a weighted combination of binary cross-entropy and Dice loss:

`Loss = 0.3 × BCE + 0.7 × Dice loss`

Alternative Tversky, focal Tversky, and Jaccard objectives were explored during development.

## Dataset and split

The project uses the INBreast dataset. The original notebook recorded 410 images grouped into 108 case hashes.

| Split | Mammograms | Mass-positive images | Case groups |
|---|---:|---:|---:|
| Training | 300 | 74 | 75 |
| Validation | 54 | 14 | 16 |
| Test | 56 | 19 | 17 |

The dataset, medical images, masks, medical reports and model checkpoints are excluded from this repository. Obtain the dataset independently from an authorized source and follow its access and use conditions.

## Reported results

The following are the saved test results from the original notebook, using a segmentation probability threshold of **0.18** on 56 test images (19 mass-positive).

| Metric | Value |
|---|---:|
| Dice (all images) | 0.6719 |
| Dice (mass-positive images, pooled pixels) | 0.6885 |
| Image-level accuracy | 78.57% |
| Image-level specificity | 81.08% |
| Image-level recall | 73.68% |
| Image-level F1 | 0.7000 |

Image-level confusion counts: TP = 14, TN = 30, FP = 7, FN = 5. A predicted image is considered positive when at least one pixel exceeds the threshold. Dice on all images includes empty-mask cases; the positive-only Dice measures overlap pooled over images with annotated masses.

These are historical experimental results, not a fresh reproduction. The original notebook also contains validation threshold exploration.

## Getting started

1. Clone the repository and install dependencies:

   ```bash
   git clone https://github.com/tanule7/mammography-segmentation-pspnet.git
   cd mammography-segmentation-pspnet
   python -m pip install -r requirements.txt
   ```

2. Obtain INBreast separately. Arrange its original DICOM and XML files as follows:

   ```text
   data/INBreast/
   ├── AllDICOMs/
   └── AllXML/
   ```

3. Open `SEMANTIC.ipynb` in Jupyter or Google Colab. In Colab, the default dataset directory is `/content/drive/MyDrive/INBreast`. Outside Colab it is `./data/INBreast`; set the `INBREAST_DATA_DIR` environment variable to override it.

4. Run the notebook in order. A GPU is recommended. The notebook starts from ImageNet weights if no existing checkpoint is found, or resumes from `best_pspnet_mass.pth` if present. Checkpoints are written to the `NOV` directory under the data folder by default; set `PSPNET_CHECKPOINT_DIR` to choose another directory. Train the model before evaluating or visualizing predictions.

Dependencies are not pinned to the original Colab environment, so exact reproduction may require version adjustments. The published notebook has cleared execution outputs; no patient imagery is embedded.

## Limitations

- This is an academic research prototype, not a validated clinical diagnostic system.
- Performance on dense breasts and external datasets remains a limitation.
- The test set is small; the reported results should not be interpreted as clinical performance.
- Training is stochastic; exact reproduction requires the original data, checkpoint and environment.

## References

- Moreira et al. (2012), *INbreast: Toward a Full-field Digital Mammographic Database*, Academic Radiology.
- Zhao et al. (2017), *Pyramid Scene Parsing Network*, CVPR.
- He et al. (2016), *Deep Residual Learning for Image Recognition*, CVPR.

## Technical Report

[View the full technical report (PDF)](semanticka%20segmentacija%20PSPNet.pdf)


## Author

Stefan Tankosic
