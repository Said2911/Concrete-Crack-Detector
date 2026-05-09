# 🔍 Concrete Crack Detector

Binary semantic segmentation of cracks in concrete surfaces using a custom U-Net trained on ~11,000 images.

---

## Overview

Cracks in concrete structures are early indicators of structural degradation. This project trains a U-Net convolutional neural network to produce pixel-level binary masks identifying crack regions in images of concrete surfaces.

---

## Dataset

**Conglomerate Concrete Crack Detection** (via Kaggle)

| Split | Images | Masks |
|-------|--------|-------|
| Train | 9,899  | 9,899 |
| Test  | 1,096  | 1,096 |

Images are resized to **256×256** and normalized with ImageNet statistics.

---

## Model Architecture

Custom **U-Net** implemented in PyTorch:

- **Encoder:** 4 downsampling blocks with channels `[64, 128, 256, 512]`
- **Bottleneck:** DoubleConv at `1024` channels
- **Decoder:** 4 upsampling blocks with skip connections
- **Output:** Single-channel sigmoid mask
- **Parameters:** 31,043,521

Each block uses: `Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU`

---

## Loss Function

Combined loss to handle class imbalance (cracks are sparse):

```
Loss = BCE(pos_weight=10.0) + Dice
```

- **BCEWithLogitsLoss** with `pos_weight=10` penalises missed crack pixels
- **Dice Loss** optimises overlap between predicted and ground-truth masks

---

## Training Setup

| Parameter     | Value         |
|---------------|---------------|
| Input size    | 256 × 256     |
| Batch size    | 16            |
| Optimizer     | Adam          |
| GPU           | Tesla T4 (Kaggle) |
| Framework     | PyTorch       |

---

## Results

Evaluated on **1,096 test images** (71,827,456 total pixels):

| Metric         | Value  |
|----------------|--------|
| Pixel Accuracy | 98.24% |
| IoU Score      | 0.5708 |
| Dice / F1      | 0.7267 |
| Precision      | 0.6481 |
| Recall         | 0.8271 |
| Specificity    | 0.9869 |

> High recall (0.827) means the model catches most cracks — missing a crack is more dangerous than a false positive, so this is the right trade-off for structural inspection tasks.

---

## Potential Improvements

- Increase training epochs (30–50)
- Larger input size (512×512)
- Data augmentation: flips, rotation, brightness jitter
- EfficientNet encoder backbone
- Test-Time Augmentation (TTA)
- Post-processing with morphological operations
- Threshold tuning (currently 0.5)

---

## Project Structure

```
├── notebook.ipynb       # Full training pipeline
├── README.md
```

---

## Requirements

```
torch
torchvision
numpy
opencv-python
matplotlib
Pillow
```

---

## Author

**MirSaid Hasanzada**