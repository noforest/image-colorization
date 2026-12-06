"""Figure pour la présentation : pourquoi LPIPS ?

Compare une image de référence à trois dégradations (bruit, flou, décalage de 2 px)
et affiche PSNR / SSIM / LPIPS sous chacune. Le décalage est invisible à l'œil,
mais PSNR et SSIM le pénalisent fortement ; LPIPS, lui, le juge quasi identique.

Usage (depuis la racine du projet) :
    .venv/bin/python src/scripts/demo_lpips.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

ROOT_DIR = Path(__file__).resolve().parents[2]
IMAGE_PATH = ROOT_DIR / "data" / "colored" / "test" / "0801x2.png"
OUT_PATH = ROOT_DIR / "data" / "image_saved" / "demo_lpips.png"

CROP = 256          # taille du patch affiché
SHIFT = 2           # décalage en pixels
NOISE_STD = 0.08    # écart-type du bruit gaussien (image dans [0, 1])
BLUR_SIGMA = 2.0    # sigma du flou gaussien


def load_patch() -> torch.Tensor:
    """Charge un patch central (1, 3, CROP, CROP) dans [0, 1], avec une marge pour le décalage."""
    img = np.asarray(Image.open(IMAGE_PATH).convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = img.shape
    top, left = (h - CROP) // 2, (w - CROP) // 2
    patch = img[top:top + CROP + SHIFT, left:left + CROP + SHIFT]
    return torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(3 * sigma)
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k1d = torch.exp(-coords**2 / (2 * sigma**2))
    k1d /= k1d.sum()
    k2d = (k1d[:, None] * k1d[None, :]).expand(3, 1, -1, -1)
    x = F.pad(x, (radius,) * 4, mode="reflect")
    return F.conv2d(x, k2d, groups=3)


def main() -> None:
    torch.manual_seed(42)
    big = load_patch()
    ref = big[..., :CROP, :CROP]

    noisy = (ref + NOISE_STD * torch.randn_like(ref)).clamp(0, 1)
    blurred = gaussian_blur(ref, BLUR_SIGMA)
    shifted = big[..., SHIFT:SHIFT + CROP, SHIFT:SHIFT + CROP]   # même scène, décalée de SHIFT px

    psnr = PeakSignalNoiseRatio(data_range=1.0)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)

    panels = [
        ("Référence", ref, None),
        ("Bruit gaussien", noisy, None),
        ("Flou gaussien", blurred, None),
        (f"Décalée de {SHIFT} px", shifted, None),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, (title, img, _) in zip(axes, panels):
        ax.imshow(img[0].permute(1, 2, 0).numpy())
        ax.set_title(title, fontsize=15, fontweight="bold")
        ax.axis("off")
        if img is ref:
            ax.text(0.5, -0.08, "PSNR = ∞   SSIM = 1\nLPIPS = 0",
                    transform=ax.transAxes, ha="center", va="top", fontsize=12)
            continue
        p = psnr(img, ref).item()
        s = ssim(img, ref).item()
        l = lpips(img, ref).item()
        print(f"{title:20s} PSNR={p:6.2f} dB  SSIM={s:.3f}  LPIPS={l:.3f}")
        ax.text(0.5, -0.08, f"PSNR = {p:.1f} dB   SSIM = {s:.2f}\nLPIPS = {l:.3f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=12)

    fig.text(0.5, -0.09, "PSNR / SSIM : plus haut = mieux      LPIPS : plus bas = mieux",
             ha="center", fontsize=11, style="italic", color="dimgray")
    plt.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Figure enregistrée : {OUT_PATH}")


if __name__ == "__main__":
    main()
