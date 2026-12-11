import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange, tqdm
import warnings
from skimage.color import lab2rgb
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from preprocessing import MyDataset, C_TRAIN_PATH_IMAGES, C_TEST_PATH_IMAGES, IMAGENET_TRAIN_PATH, DATA_DIR

CHECKPOINT = DATA_DIR / "checkpoints" / "lab_unet_rgb.pth"


def tqdm_showwarning(message, category, filename, lineno, file=None, line=None):
    tqdm.write(
        warnings.formatwarning(message, category, filename, lineno, line),
        file=file,
    )

warnings.showwarning = tqdm_showwarning
warnings.filterwarnings(
        "ignore",
        message=r".*Conversion from CIE-LAB, via XYZ to sRGB color space.*",
        category=UserWarning,
    )

class RGBInputDataset(MyDataset):
    """
    Return RGB model input while retaining the original Lab channels.
    The pretrained model expects RGB images as input
    """

    def __getitem__(self, index):
        x_lab, target_ab = super().__getitem__(index)  # x_lab: (4, H, W)

        L = x_lab[0].cpu().numpy() * 50.0 + 50.0
        ab = x_lab[1:3].cpu().numpy() * 110.0

        lab = np.stack((L, ab[0], ab[1]), axis=-1).astype(np.float32)
        rgb = np.clip(lab2rgb(lab), 0.0, 1.0)
        x_rgb = torch.from_numpy(rgb).permute(2, 0, 1).float()

        return x_rgb, target_ab, x_lab


class LabInput(nn.Module):
    """Entrée 4 canaux de nos UNet (L, ab des clics, masque) -> RGB pour l'encodeur ResNet34.

    Même conversion que RGBInputDataset (le masque est ignoré). Permet d'évaluer le modèle
    pré-entraîné avec UNet.test et show_model.predict, dans les mêmes conditions que A, B, D.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        lab = x[:, :3].detach().cpu().numpy().transpose(0, 2, 3, 1) * np.array([50.0, 110.0, 110.0])
        lab[..., 0] += 50.0
        rgb = np.clip(lab2rgb(lab.astype(np.float32), channel_axis=-1), 0.0, 1.0)
        return self.model(torch.from_numpy(rgb).permute(0, 3, 1, 2).float().to(x.device))


def load_lab_input(weights, device="cpu"):
    model = build_model(device, encoder_weights=None)   # poids ImageNet déjà dans le .pth
    model.load_state_dict(torch.load(weights, map_location=device))
    return LabInput(model).to(device)


def build_model(device, encoder_weights="imagenet"):
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=2,
        activation="tanh",
    ).to(device)
    return model

def lab_batch_to_rgb_tensor(L_norm, ab_norm, device):
    # Inputs: L (N,1,H,W), ab (N,2,H,W)
    L = L_norm[:, 0].detach().cpu().numpy() * 50.0 + 50.0
    ab = ab_norm.detach().cpu().numpy() * 110.0

    lab = np.stack([L, ab[:, 0], ab[:, 1]], axis=-1).astype(np.float32)
    rgb = np.clip(lab2rgb(lab), 0.0, 1.0)

    # TorchMetrics expects NCHW.
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().to(device)


def train_model(model, train_loader, valid_loader, device, epochs=50, patience=10):
    for param in model.encoder.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-3,
    )
    show_model(model)

    criterion = nn.L1Loss()

    lpips_metric = LearnedPerceptualImagePatchSimilarity(
        net_type="alex",
        normalize=False,
    ).to(device).eval()

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    best_valid_loss = float("inf")
    epochs_without_improvement = 0

    history = {
        "train_loss": [],
        "val_L1": [],
        "val_PSNR": [],
        "val_SSIM": [],
        "val_LPIPS": [],
    }
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

    history_path = CHECKPOINT.parent / "history.json"

    for epoch in trange(epochs):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for x_rgb, target_ab, x_lab in train_loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            target_ab = target_ab.to(device, non_blocking=True)

            pred_ab = model(x_rgb)
            loss = criterion(pred_ab, target_ab)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()
            train_batches += 1
        train_loss = train_loss_sum / max(train_batches, 1)
        model.eval()

        val_l1_sum = 0.0
        val_batches = 0
        psnr_metric.reset()
        ssim_metric.reset()
        lpips_metric.reset()

        with torch.no_grad():
            for x_rgb, target_ab, x_lab in valid_loader:
                x_rgb = x_rgb.to(device, non_blocking=True)
                target_ab = target_ab.to(device, non_blocking=True)
                x_lab = x_lab.to(device, non_blocking=True)

                pred_ab = model(x_rgb)

                val_l1_sum += criterion(pred_ab, target_ab).item()
                val_batches += 1

                pred_rgb = lab_batch_to_rgb_tensor(x_lab[:, 0:1], pred_ab, device)
                target_rgb = lab_batch_to_rgb_tensor(x_lab[:, 0:1], target_ab, device)

                for pred_img, target_img in zip(pred_rgb, target_rgb):
                    pred_img = pred_img.unsqueeze(0)
                    target_img = target_img.unsqueeze(0)

                    psnr_metric.update(pred_rgb, target_rgb)
                    ssim_metric.update(target_img, pred_img)
                    lpips_metric.update(pred_rgb, target_rgb)


        val_l1 = val_l1_sum / max(val_batches, 1)
        val_psnr = psnr_metric.compute().item()
        val_ssim = ssim_metric.compute().item()
        val_lpips = lpips_metric.compute().item()

        history["train_loss"].append(train_loss)
        history["val_L1"].append(val_l1)
        history["val_PSNR"].append(val_psnr)
        history["val_SSIM"].append(val_ssim)
        history["val_LPIPS"].append(val_lpips)

        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)


        tqdm.write(
            f"Epoch {epoch + 1}/{epochs}: "
            f"train L1={train_loss:.4f}, valid L1={val_l1:.4f}"
        )

        if val_l1 < best_valid_loss:
            best_valid_loss = val_l1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), CHECKPOINT)
            tqdm.write(f"Saved best model to {CHECKPOINT}")
        else:
            epochs_without_improvement += 1
            tqdm.write(
                f"No validation improvement for "
                f"{epochs_without_improvement}/{patience} epoch(s)"
            )

        if epochs_without_improvement >= patience:
            tqdm.write(f"Early stopping after epoch {epoch + 1}.")
            break

def show_model(model):
    print(model)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")


@torch.no_grad()
def run_test(model, test_loader, device):
    model.eval()

    for batch_idx, (x_rgb, _target_ab, x_lab) in enumerate(test_loader):
        x_rgb = x_rgb.to(device)
        x_lab = x_lab.to(device)

        # The model receives the RGB image.
        pred_ab = model(x_rgb)

        # Use the original Lab tensor for luminance and hint channels.
        L = x_lab[0, 0].cpu().numpy() * 50.0 + 50.0
        ab = pred_ab[0].cpu().numpy() * 110.0

        # Preserve hint colors from the original four-channel Lab input.
        hint_mask = x_lab[0, 3].cpu().numpy() > 0.5
        hint_ab = x_lab[0, 1:3].cpu().numpy() * 110.0
        ab[:, hint_mask] = hint_ab[:, hint_mask]

        lab = np.empty((L.shape[0], L.shape[1], 3), dtype=np.float32)
        lab[..., 0] = L
        lab[..., 1] = ab[0]
        lab[..., 2] = ab[1]

        rgb = np.clip(lab2rgb(lab), 0.0, 1.0)

        plt.figure(figsize=(8, 8))
        plt.imshow(rgb)
        plt.axis("off")
        plt.title("Colorized result")
        plt.show()
        # plt.imsave("outputs/colorized.png", rgb)

def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--test",
        metavar="IMAGE_PATH",
        type=str,
        help="Run inference on one image",
    )
    mode.add_argument("--retrain", action="store_true", help="Train and save model parameters")
    mode.add_argument("--eval", metavar="WEIGHTS", type=str,
                      help="métriques sur les 100 images de test, mêmes conditions que UNet.test (10 clics auto)")
    args = parser.parse_args()

    if args.eval:   # avant la lecture de data/colored/train, inutile ici
        from model import UNet
        device = "cuda" if torch.cuda.is_available() else "cpu"
        UNet.test(load_lab_input(args.eval, device), device)   # UNet.test n'utilise que self(x), self.to, self.eval
        return

    train_image_paths = np.asarray(sorted(C_TRAIN_PATH_IMAGES.iterdir()))
    train_image_paths = np.concatenate([train_image_paths, sorted(IMAGENET_TRAIN_PATH.iterdir())]) # train with the imagenet images
    valid_image_paths = np.asarray(sorted(C_TEST_PATH_IMAGES.iterdir()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(device)

    if args.test:
        if not CHECKPOINT.exists():
            raise FileNotFoundError(
                f"No checkpoint found at {CHECKPOINT}. Run with --retrain first."
            )

        model.load_state_dict(torch.load(CHECKPOINT, map_location=device))

        test_dataset = RGBInputDataset([args.test], split="test")
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        run_test(model, test_loader, device)

    elif args.retrain:
        train_dataset = RGBInputDataset(train_image_paths, split="train", n_aug=1)
        valid_dataset = RGBInputDataset(valid_image_paths, split="valid")

        train_loader = DataLoader(
            train_dataset, batch_size=8, shuffle=True, num_workers=0
        )
        valid_loader = DataLoader(
            valid_dataset, batch_size=8, shuffle=False, num_workers=0
        )
        train_model(model, train_loader, valid_loader, device, epochs=50)

if __name__ == "__main__":
    main()
