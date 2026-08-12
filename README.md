# Aerial Land-Cover Segmentation

Pixel-level semantic segmentation of aerial/drone imagery into 5 land-cover classes
(buildings, woodland, water, roads, background) using a U-Net with a pretrained
EfficientNet-B0 encoder. Trained on LandCover.ai, evaluated on a held-out test set,
and shipped as a deployable Gradio app.

**Test mIoU: 0.7224 | Pixel accuracy: 0.9217**

![Example](assets/demo_example.png)
*Left: input · center: segmentation overlay · right: predicted class map*

## Problem

Given an RGB aerial image, predict a per-pixel class map over a fixed set of
land-cover classes. This powers applications like urban planning, disaster
damage assessment, and infrastructure monitoring, where manual review of
satellite/drone imagery no longer scales.

## Model & Results

U-Net with ImageNet-pretrained EfficientNet-B0 encoder (via
`segmentation-models-pytorch`), trained on 512×512 tiles with 0.5·Dice + 0.5·Focal
(gamma=2) loss, lr 5e-5, augmentation p=0.5. Held-out test set: 1602 tiles.

| class      | IoU    | Dice   | precision | recall |
|------------|--------|--------|-----------|--------|
| background | 0.8751 | 0.9334 | 0.9759    | 0.8945 |
| building   | 0.5203 | 0.6845 | 0.5454    | 0.9188 |
| woodland   | 0.8663 | 0.9284 | 0.8954    | 0.9638 |
| water      | 0.8901 | 0.9419 | 0.9197    | 0.9651 |
| road       | 0.4600 | 0.6301 | 0.5032    | 0.8428 |
| **mean**   | **0.7224** | | **acc 0.9217** | |

Baseline (from-scratch U-Net, plain CE): test mIoU 0.5316 → +0.19 mIoU.

## Architecture

```
 input RGB/BGR tile 512×512
      │
 ┌────▼────┐         skip connections (×4)      ┌───────────┐
 │ encoder │ ─────────────────────────────────▶ │  decoder  │ ──▶ 5-channel logits ─▶ argmax
 │ EffNet-B0│                                   │  U-Net    │
 └─────────┘                                   └───────────┘
```

Inputs larger than 512 px are tiled with 64 px overlap; logits are averaged
across overlapping tiles before argmax.

## Deliverables & journey

| week | deliverable |
|------|-------------|
| 1 | data pipeline + EDA (sample dataset), `notebooks/aerial-segmentation-week1-foundations.ipynb` |
| 2 | tiling, augmentation, dataloaders, `notebooks/aerial-segmentation-week2-data-engineering.ipynb` |
| 3 | from-scratch U-Net baseline (test mIoU 0.5316), `notebooks/week-3-unet.ipynb` |
| 4 | pretrained EfficientNet-B0 + Dice/Focal + sweeps (test mIoU 0.7224), `notebooks/week-4-finetuning.ipynb` |
| 5 | per-class metrics, confusion matrix, failure + robustness analysis, `WEEK5_EVALUATION.md` |
| 6 | TorchScript export, Gradio demo, this repo |

Full evaluation: `WEEK5_EVALUATION.md` · worst/best prediction galleries and
confusion matrix heatmap in `assets/`.

## Running the demo

```bash
pip install -r requirements.txt
python app.py          # opens local Gradio UI at http://127.0.0.1:7860
```

Or deploy to Hugging Face Spaces: push this repo to a new Gradio Space
(CPU basic is enough; the model is ~25 MB and runs on CPU in ~1 s/tile).

## Reproducing the model

```bash
# 1. tiles + splits: utils.py (split_images) from notebooks/week-3-unet.ipynb
# 2. train: notebooks/week-4-finetuning.ipynb (writes week4_outputs/)
python export_model.py        # best_week4_model.pth -> models/traced_unet.pt
```

The traced module expects the exact training preprocessing: uint8 BGR, / 255,
no ImageNet normalization (`app.py` replicates this).

## Project summary

*Trained a semantic segmentation U-Net (EfficientNet-B0 encoder) to classify
every pixel of aerial imagery into 5 land-cover classes, reaching 0.72 mean IoU
on held-out LandCover.ai test tiles — up from a 0.53 from-scratch U-Net baseline
via transfer learning, Dice+Focal loss, and LR/augmentation sweeps. Built the
full ML lifecycle from a validated data pipeline (tiling, augmentation,
dataloaders) through a rigorous evaluation (per-class metrics, confusion
matrix, robustness checks) to a deployed TorchScript model behind an upload-
and-infer Gradio demo.*

## License

MIT — see [LICENSE](LICENSE). LandCover.ai is research-use; verify before redistribution.