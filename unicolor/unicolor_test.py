from pathlib import Path
import csv
import sys

import numpy as np
import torch
from PIL import Image
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.image import (
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
)


from sample.colorizer import Colorizer

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = (SCRIPT_DIR / "../../src").resolve()
PROJECT_ROOT = SRC_DIR.parent

# Put these first so project modules are found consistently.
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

from hints import auto_clicks  # or import from your own module


INPUT_DIR = Path("../data/colored/test")
OUTPUT_DIR = Path("../data/colored/unicolor")
CHECKPOINT = "framework/checkpoints/unicolor_imagenet/imagenet_step142124.ckpt"
SIZE = 256
N_CLICKS = 10


def to_metric_tensor(image, device):
    """RGB uint8/PIL image -> float tensor (1, 3, H, W), range [0, 1]."""
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
    image = np.asarray(image)

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    return (
        torch.from_numpy(image.copy())
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        .unsqueeze(0)
        .to(device)
    )


def make_unicolor_hints(rgb_image, click_positions, size=256):
    """
    rgb_image: PIL RGB image at original resolution
    click_positions: [(y, x), ...] from auto_clicks()
    Returns UniColor points: [{"index": [y, x], "color": [r, g, b]}, ...]
    """
    original_w, original_h = rgb_image.size
    rgb_resized = rgb_image.resize((size, size), Image.Resampling.LANCZOS)

    points = []
    for y, x in click_positions:
        # Map original-image coordinates onto the resized RGB image.
        y_resized = min(int(y * size / original_h), size - 1)
        x_resized = min(int(x * size / original_w), size - 1)

        # UniColor's hint grid is 16 x 16; each grid location is 16 pixels apart.
        grid_y = min(y_resized // 16, 15)
        grid_x = min(x_resized // 16, 15)

        # Use the RGB color at the corresponding location in the resized image.
        rgb = rgb_resized.getpixel((x_resized, y_resized))

        points.append({
            "index": [grid_y * 16, grid_x * 16],
            "color": list(rgb),
        })

    return points


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    colorizer = Colorizer(
        CHECKPOINT,
        device,
        [SIZE, SIZE],
        load_clip=True,
        load_warper=True,
    )

    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips = LearnedPerceptualImagePatchSimilarity(
        net_type="alex",
        normalize=True,
    ).to(device)

    rows = []

    image_paths = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    for path in image_paths:
        # Keep the RGB reference for hint colors and evaluation.
        reference = Image.open(path).convert("RGB")
        reference_256 = reference.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        ref_np = np.asarray(reference_256)

        # UniColor receives grayscale.
        gray = reference.convert("L").resize(
            (SIZE, SIZE), Image.Resampling.LANCZOS
        )

        # auto_clicks returns (y, x) coordinates in original-image space.
        clicks = auto_clicks(str(path), n=N_CLICKS)
        original_w, original_h = reference.size

        hints = []
        for y, x in clicks:
            # Map to the model's 16x16 hint grid; each grid cell is 16 pixels.
            grid_y = min(int(y * 16 / original_h), 15)
            grid_x = min(int(x * 16 / original_w), 15)

            # Sample the hint color from the original RGB image.
            color_rgb = reference.getpixel((min(x, original_w - 1),
                                            min(y, original_h - 1)))

            hints.append({
                "index": [grid_y * 16, grid_x * 16],
                "color": list(color_rgb),
            })

        result = colorizer.sample(gray, hints, topk=100)

        if isinstance(result, Image.Image):
            result = result.convert("RGB").resize(
                (SIZE, SIZE), Image.Resampling.LANCZOS
            )
            result_np = np.asarray(result)
        else:
            result_np = np.asarray(result)
            if result_np.dtype != np.uint8:
                if result_np.max() <= 1.0:
                    result_np = result_np * 255.0
                result_np = np.clip(result_np, 0, 255).astype(np.uint8)
            result_np = np.asarray(
                Image.fromarray(result_np).convert("RGB").resize(
                    (SIZE, SIZE), Image.Resampling.LANCZOS
                )
            )

        output_path = OUTPUT_DIR / f"{path.stem}_colorized.png"
        Image.fromarray(result_np).save(output_path)

        pred_t = to_metric_tensor(result_np, device)
        ref_t = to_metric_tensor(ref_np, device)

        # Grayscale baseline represented as three-channel RGB.
        gray_rgb = np.repeat(np.asarray(gray)[..., None], 3, axis=2)
        gray_t = to_metric_tensor(gray_rgb, device)

        psnr.reset()
        ssim.reset()
        lpips.reset()
        psnr.update(pred_t, ref_t)
        ssim.update(pred_t, ref_t)
        lpips.update(pred_t, ref_t)

        colorized_metrics = (
            psnr.compute().item(),
            ssim.compute().item(),
            lpips.compute().item(),
        )

        psnr.reset()
        ssim.reset()
        lpips.reset()
        psnr.update(gray_t, ref_t)
        ssim.update(gray_t, ref_t)
        lpips.update(gray_t, ref_t)

        gray_metrics = (
            psnr.compute().item(),
            ssim.compute().item(),
            lpips.compute().item(),
        )

        rows.append({
            "image": path.name,
            "colorized_PSNR": colorized_metrics[0],
            "colorized_SSIM": colorized_metrics[1],
            "colorized_LPIPS": colorized_metrics[2],
            "gray_PSNR": gray_metrics[0],
            "gray_SSIM": gray_metrics[1],
            "gray_LPIPS": gray_metrics[2],
        })

        print(f"Processed {path.name}")

    if rows:
        csv_path = OUTPUT_DIR / "metrics.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        print(f"Saved images to {OUTPUT_DIR}")
        print(f"Saved per-image metrics to {csv_path}")


if __name__ == "__main__":
    main()
