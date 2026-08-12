"""Gradio demo: upload an aerial image -> colorized 5-class segmentation overlay.

Model: Week-4 EfficientNet-B0 U-Net (traced TorchScript, models/traced_unet.pt).
Trained on uint8 BGR tiles normalized by /255 only (no ImageNet norm) - the
preprocessing below mirrors the training pipeline exactly. Inputs larger than
512px are tiled with 64px overlap and logits are averaged before argmax.
"""
import numpy as np
import torch
import gradio as gr
import spaces
from threading import Lock

CLASS_NAMES = ["background", "building", "woodland", "water", "road"]
CLASS_COLORS = np.array(
    [[0, 0, 0], [169, 169, 169], [139, 134, 128], [211, 211, 211], [255, 255, 255]],
    dtype=np.uint8,
)
TILE = 512
OVERLAP = 64
_GPU = Lock()

model = torch.jit.load("models/traced_unet.pt", map_location="cpu")
model.eval()


def _tile_coords(h, w):
    stride = TILE - OVERLAP
    coords = []
    y = 0
    while y < h:
        y1 = min(y + TILE, h)
        y0 = max(0, y1 - TILE)
        x = 0
        while x < w:
            x1 = min(x + TILE, w)
            x0 = max(0, x1 - TILE)
            coords.append((y0, x0, y1, x1))
            if x1 == w:
                break
            x += stride
        if y1 == h:
            break
        y += stride
    return coords


@torch.no_grad()
def _predict_tile(img_bgr):
    h, w = img_bgr.shape[:2]
    pad_b, pad_r = TILE - h, TILE - w
    tile = np.pad(img_bgr, ((0, pad_b), (0, pad_r), (0, 0))) if (pad_b or pad_r) else img_bgr
    x = torch.from_numpy(tile.astype(np.float32).transpose(2, 0, 1)) / 255.0
    return model(x.unsqueeze(0))[0, :, :h, :w]


@spaces.GPU(duration=90)
def predict(img_rgb):
    with _GPU:
        img_bgr = img_rgb[:, :, ::-1]
        h, w = img_bgr.shape[:2]
        if h <= TILE and w <= TILE:
            logits = _predict_tile(img_bgr)
        else:
            logits = torch.zeros(5, h, w, dtype=torch.float32)
            counts = torch.zeros(h, w, dtype=torch.float32)
            for y0, x0, y1, x1 in _tile_coords(h, w):
                out = _predict_tile(img_bgr[y0:y1, x0:x1])
                logits[:, y0:y1, x0:x1] += out
                counts[y0:y1, x0:x1] += 1
            logits /= counts
        mask = torch.argmax(logits, dim=0).numpy().astype(np.uint8)
        colored = CLASS_COLORS[mask]
        overlay = np.where(colored > 0, (0.6 * img_rgb + 0.4 * colored).astype(np.uint8), img_rgb)
        pixels = mask.size
        shares = {CLASS_NAMES[c]: float((mask == c).sum()) / pixels for c in range(5)}
        return overlay, colored, shares


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Aerial image (RGB)", sources=["upload"]),
    outputs=[
        gr.Image(type="numpy", label="Segmentation overlay"),
        gr.Image(type="numpy", label="Predicted classes"),
        gr.Label(label="Class coverage"),
    ],
    title="Aerial Land-Cover Segmentation",
    description="EfficientNet-B0 U-Net trained on LandCover.ai (mIoU 0.72). "
    "Classes: background, building, woodland, water, road.",
)

if __name__ == "__main__":
    demo.launch()