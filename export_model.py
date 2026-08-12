"""Export the Week-4 checkpoint (best_week4_model.pth) to a traced TorchScript module.

The checkpoint is a plain state_dict of an smp.Unet(efficientnet-b0, in=3, out=5).
The model was trained on raw uint8 tiles divided by 255 (BGR channel order, no
ImageNet normalization) - the exported module expects exactly that input.
"""
import argparse
import numpy as np
import torch
import segmentation_models_pytorch as smp


def load_model(ckpt: str, device: torch.device) -> torch.nn.Module:
    model = smp.Unet(encoder_name="efficientnet-b0", encoder_weights="imagenet",
                     in_channels=3, classes=5)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="week4_outputs/best_week4_model.pth")
    ap.add_argument("--out", default="models/traced_unet.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    example = torch.rand(1, 3, 512, 512, device=device)
    traced = torch.jit.trace(model, example)
    traced.save(args.out)
    print(f"saved {args.out}")

    with torch.no_grad():
        for _ in range(3):
            x = torch.rand(1, 3, 512, 512, device=device)
            a = torch.argmax(traced(x), dim=1)
            b = torch.argmax(model(x), dim=1)
            assert torch.equal(a.cpu(), b.cpu()), "traced output diverged from original"
    print("verify: traced argmax identical to original on random inputs")


if __name__ == "__main__":
    main()