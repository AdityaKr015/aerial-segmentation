---
title: Aerial Land-Cover Segmentation
emoji: 🛰️
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Aerial Land-Cover Segmentation

Pixel-level semantic segmentation of aerial/drone imagery into 5 land-cover
classes (background, building, woodland, water, road) using a U-Net with a
pretrained EfficientNet-B0 encoder, trained on LandCover.ai.

**Test mIoU 0.7224** (from-scratch U-Net baseline: 0.5316). Full project,
evaluation report and notebooks: [github.com/AdityaKr015/aerial-segmentation](https://github.com/AdityaKr015/aerial-segmentation).

Upload an aerial image (or a screenshot) to see the colorized segmentation overlay.