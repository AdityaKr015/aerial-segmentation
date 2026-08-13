# Aerial Land-Cover Segmentation

Pixel-level semantic segmentation of aerial/drone imagery into 5 land-cover
classes (background, building, woodland, water, road) with a U-Net trained in
PyTorch on the **LandCover.ai** dataset — from a from-scratch baseline to a
pretrained-encoder model, evaluated rigorously and shipped as a deployed demo.

**Test mIoU: 0.7224 | Pixel accuracy: 0.9217 | +0.19 mIoU over baseline**

![Example](assets/demo_example.png)
*Left: input · center: segmentation overlay · right: predicted class map*

---

## Research question

> How much does an ImageNet-pretrained EfficientNet-B0 encoder improve
> semantic segmentation over a U-Net trained from scratch on the same data?

The project compares a from-scratch U-Net baseline against a U-Net with a
pretrained EfficientNet-B0 encoder under identical data, loss, and evaluation
conditions.

---

## Dataset

[LandCover.ai](https://zenodo.org/record/5293908) — 41 high-resolution aerial
orthophotos (~9000×9000 px each), tiled into 512×512 patches with the official
splitter (edge patches dropped), so results are comparable to published
benchmarks.

| Split | Tiles |
|---|---:|
| Train | 7,470 |
| Validation | 1,602 |
| Test | 1,602 |
| **Total** | **10,674** |

**Classes:** Background, Building, Woodland, Water, Road (single-channel masks,
pixel value = class id). Class distribution is heavily imbalanced (background
dominates), which motivates the Dice+Focal loss used later.

---

## Models

| | Baseline | Improved |
|---|---|---|
| Architecture | U-Net from scratch | U-Net + **EfficientNet-B0** (ImageNet-pretrained, via `segmentation-models-pytorch`) |
| Loss | plain cross-entropy | 0.5·Dice + 0.5·Focal (γ=2) |
| Extras | — | LR / augmentation sweeps |
| **Test mIoU** | 0.5316 | **0.7224** |

---

## Architecture

### Custom U-Net (Baseline)

![Baseline Architecture](assets/architecture_baseline.png)

*U-Net from scratch with encoder channels: 32 → 64 → 128 → 256 → 512, skip
connections, and transposed-convolution decoder.*

### EfficientNet-B0 U-Net (Improved)

![Pretrained Architecture](assets/architecture_pretrained.png)

*U-Net with EfficientNet-B0 encoder (ImageNet-pretrained); decoder stages
up-convolve and concat the matching encoder stages via skip connections.*

Input images larger than 512 px are tiled with 64 px overlap; logits are
averaged across overlapping tiles before argmax.

---

## Results

Held-out test set (1,602 tiles, no overlap with training):

| class      | IoU    | Dice   | precision | recall |
|------------|--------|--------|-----------|--------|
| background | 0.8751 | 0.9334 | 0.9759    | 0.8945 |
| building   | 0.5203 | 0.6845 | 0.5454    | 0.9188 |
| woodland   | 0.8663 | 0.9284 | 0.8954    | 0.9638 |
| water      | 0.8901 | 0.9419 | 0.9197    | 0.9651 |
| road       | 0.4600 | 0.6301 | 0.5032    | 0.8428 |
| **mean**   | **0.7224** | — | **acc 0.9217** | — |

The pretrained model improved mean IoU by **+0.19** (0.5316 → 0.7224) over the
from-scratch baseline. The remaining weak classes are building and road —
small-object classes with high recall but lower precision, the classic
imbalance/boundary failure mode.

### Confusion matrix

![Confusion matrix](assets/week5_confusion_matrix.png)

### Prediction galleries

Best 10 predictions (left) and worst 10 (right) on the test set:

![Best 10](assets/week5_best10.png)

![Worst 10](assets/week5_worst10.png)

### Robustness

Performance under brightness/contrast shift, Gaussian noise, and combined
perturbations:

![Robustness grid](assets/week5_robustness_grid.png)

---

## Evaluation

Full evaluation (per-class IoU/Dice, confusion matrix, failure analysis,
robustness checks): [`WEEK5_EVALUATION.md`](WEEK5_EVALUATION.md) and
`notebooks/week-5-evaluation.ipynb`.

---

## Deployment

The best model was exported to **TorchScript** and verified against the
original PyTorch model:

```
models/
└── traced_unet.pt   (25 MB, CPU inference ~1 s/tile)
```

It runs behind a Gradio app: upload an aerial image → colorized 5-class overlay.

**Live demo:** [huggingface.co/spaces/AdiKr25/aerial-segmentation-efficientnet-b0](https://huggingface.co/spaces/AdiKr25/aerial-segmentation-efficientnet-b0)

```bash
pip install -r requirements.txt
python app.py          # opens local Gradio UI at http://127.0.0.1:7860
```

---

## Project structure

```
├ app.py                         # Gradio demo (TorchScript inference)
├ export_model.py                # .pth -> traced TorchScript module
├ utils.py                       # tiling, dataset, training utilities
├ requirements.txt               # minimal demo deps
├ WEEK5_EVALUATION.md            # metrics, failure modes, robustness
├ models/
│   └── traced_unet.pt           # exported model
├ assets/                        # example outputs (demo, galleries, figures)
├ notebooks/                     # week-1 EDA … week-5 evaluation
└ aerial-segmentation-efficientnet-b0/   # HF Space (Gradio, ZeroGPU)
```

---

## Reproducing the model

```bash
# 1. tiles + splits: utils.py (split_images) from notebooks/week-3-unet.ipynb
# 2. train: notebooks/week-4-finetuning.ipynb (writes week4_outputs/)
python export_model.py        # best_week4_model.pth -> models/traced_unet.pt
```

The traced module expects the exact training preprocessing: uint8 BGR, / 255,
no ImageNet normalization (`app.py` replicates this).

Week-by-week journey: `notebooks/week-1-sample-eda.ipynb` (EDA) →
`week-2-data-engineering-landcoverai.ipynb` (tiling, augmentation, loaders) →
`week-3-unet.ipynb` (baseline) → `week-4-finetuning.ipynb` (pretrained encoder,
Dice+Focal, sweeps) → `week-5-evaluation.ipynb` (analysis).

---

## Key finding

Transfer learning + loss engineering works: the pretrained EfficientNet-B0
U-Net with Dice+Focal loss reached **0.7224 mean IoU** on the LandCover.ai test
set versus **0.5316** for the from-scratch U-Net with plain cross-entropy —
a 36% relative improvement, driven mostly by better recall on the rare
building/road classes.

---

## Future improvements

- Tiled inference for arbitrarily large aerial images (already done in the demo; extend to evaluation)
- Stronger class-imbalance handling (class-weighted sampling, oversampling rare-class tiles)
- Boundary-aware losses (e.g. boundary-weighted Dice) for road/building edges
- Additional backbones (ResNet34, DeepLabV3+ head) and ensembling
- Multi-class thresholding / post-processing to close the road precision gap

---

## Portfolio summary

*Trained a semantic segmentation U-Net (EfficientNet-B0 encoder) to classify
every pixel of aerial imagery into 5 land-cover classes, reaching 0.72 mean IoU
on held-out LandCover.ai test tiles — up from a 0.53 from-scratch U-Net baseline
via transfer learning, Dice+Focal loss, and LR/augmentation sweeps. Built the
full ML lifecycle from a validated data pipeline (tiling, augmentation,
dataloaders) through a rigorous evaluation (per-class metrics, confusion
matrix, robustness checks) to a deployed TorchScript model behind an upload-
and-infer Gradio demo.*

---

## License

MIT — see [LICENSE](LICENSE). LandCover.ai is research-use; verify before redistribution.

---

## Acknowledgements

This project was inspired by the comparison methodology and results reported in
the [hs4work-done/Aerial-Image-Semantic-Segmentation](https://github.com/hs4work-done/Aerial-Image-Semantic-Segmentation) repository, which provided a clean reference architecture and evaluation framework.