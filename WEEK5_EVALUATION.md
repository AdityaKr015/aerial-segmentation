# Week 5 — Evaluation Report

**Model:** EfficientNet-B0 U-Net, Dice+Focal loss, lr=5e-5, aug_p=0.5 — best Week-4 checkpoint (`best_week4_model.pth`).
**Evaluation set:** held-out test split of LandCover.ai, 1602 tiles of 512x512 (same tiles/splits as Weeks 3-4).

## 1. Per-class metrics on the test set

     class    iou   dice  precision  recall  support_px
background 0.8751 0.9334     0.9759  0.8945   239926712
  building 0.5203 0.6845     0.5454  0.9188     3956554
  woodland 0.8663 0.9284     0.8954  0.9638   144170112
     water 0.8901 0.9419     0.9197  0.9651    24388122
      road 0.4600 0.6301     0.5032  0.8428     7513188

**Mean IoU: 0.7224** | **Pixel accuracy: 0.9217**

## 2. Confusion matrix

Pixel-count and row-normalized heatmaps are saved as `week5_confusion_matrix.png`.

Top-5 misclassification pairs (ground truth -> prediction):

- `background` -> `woodland`: 15,525,821 px
- `background` -> `road`: 5,195,417 px
- `woodland` -> `background`: 3,925,586 px
- `background` -> `building`: 2,838,046 px
- `background` -> `water`: 1,758,542 px

## 3. Worst / best predictions

- Worst-10 gallery: `week5_worst10.png` (tile indices 869, 923, 531, 369, 324, 877, 899, 287, 217, 557)
- Best-10 gallery: `week5_best10.png` (tile indices 1542, 1528, 1403, 148, 66, 62, 1399, 1379, 154, 1500)

## 4. Robustness check

Synthetic brightness/contrast shifts and gaussian noise applied to the uint8 tiles before the model's /255 normalization.

        condition   mIoU  iou_background  iou_building  iou_woodland  iou_water  iou_road  delta_mIoU
            clean 0.7224          0.8751        0.5204        0.8663     0.8901    0.4600      0.0000
  dark (beta=-40) 0.7064          0.8632        0.5073        0.8545     0.8527    0.4540     -0.0160
bright (beta=+40) 0.7137          0.8732        0.5056        0.8636     0.8790    0.4472     -0.0087
    contrast x0.7 0.7144          0.8733        0.5062        0.8664     0.8720    0.4542     -0.0080
    contrast x1.4 0.7028          0.8652        0.4823        0.8581     0.8758    0.4328     -0.0196
   noise sigma=10 0.4391          0.4450        0.4556        0.7033     0.1669    0.4247     -0.2833
   noise sigma=25 0.0840          0.0468        0.2614        0.0153     0.0608    0.0354     -0.6384
   noise sigma=50 0.0261          0.0288        0.0121        0.0308     0.0583    0.0007     -0.6963

## 5. Known failure modes and likely causes

- **Weakest class**: `road` has the lowest IoU (0.460); `road` has the lowest precision (0.503) — rare, fragmented classes are over-predicted or missed (see the metrics table).
- **Largest confusion pair**: ground-truth `background` predicted as `woodland` (15,525,821 px) — spectral similarity, shadow, or boundary smearing.
- **Second pair**: `background` -> `road` (5,195,417 px).
- **Boundary errors**: thin class transitions (road edges, roof outlines) smear across 1-2 px, adding false positives on both sides of the edge.
- **Small-object misses**: compact buildings and road fragments inside the worst tiles (`week5_worst10.png`) are missed or merged into background/woodland.
- **Most harmful perturbation**: `noise sigma=50` (mIoU 0.0261, delta -0.6963) — see the robustness table.
