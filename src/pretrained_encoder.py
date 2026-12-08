import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange
from skimage.color import lab2rgb
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from preprocessing import MyDataset, C_TRAIN_PATH_IMAGES, C_TEST_PATH_IMAGES, IMAGENET_TRAIN_PATH, DATA_DIR

CHECKPOINT = DATA_DIR / "checkpoints" / "lab_unet.pth"

def build_model(device):
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=4,
        classes=2,
        activation=None,
    ).to(device)
    return model

def lab_batch_to_rgb(L_norm, ab_norm):
    """Convert normalized L and ab batches (N,1,H,W), (N,2,H,W) to RGB."""
    L = L_norm[:, 0].cpu().numpy() * 50.0 + 50.0
    ab = ab_norm.cpu().numpy() * 110.0

    lab = np.stack([L, ab[:, 0], ab[:, 1]], axis=-1).astype(np.float32)
    return np.clip(lab2rgb(lab), 0.0, 1.0)


def train_model(model, train_loader, valid_loader, device, epochs=50, patience=10):
    for param in model.encoder.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-3,
    )
    show_model(model)

    criterion = nn.L1Loss()

    lpips_metric = lpips.LPIPS(net="alex").to(device).eval()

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

        for x, target_ab in train_loader:
            x = x.to(device, non_blocking=True)
            target_ab = target_ab.to(device, non_blocking=True)

            pred_ab = model(x)
            loss = criterion(pred_ab, target_ab)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()
        train_loss = train_loss_sum / max(train_batches, 1)
        model.eval()

        val_l1_sum = psnr_sum = ssim_sum = lpips_sum = 0.0
        val_images = 0

        with torch.no_grad():
            for x, target_ab in valid_loader:
                x = x.to(device, non_blocking=True)
                target_ab = target_ab.to(device, non_blocking=True)
                pred_ab = model(x)
                val_l1_sum += criterion(pred_ab, target_ab).item()

                pred_rgb = lab_batch_to_rgb(x[:, 0:1], pred_ab)
                target_rgb = lab_batch_to_rgb(x[:, 0:1], target_ab)

                for pred_img, target_img in zip(pred_rgb, target_rgb):
                    psnr_sum += peak_signal_noise_ratio(
                        target_img, pred_img, data_range=1.0
                    )
                    ssim_sum += structural_similarity(
                        target_img,
                        pred_img,
                        channel_axis=-1,
                        data_range=1.0,
                    )

                    pred_tensor = torch.from_numpy(
                        pred_img.transpose(2, 0, 1)
                    ).float().unsqueeze(0).to(device)
                    target_tensor = torch.from_numpy(
                        target_img.transpose(2, 0, 1)
                    ).float().unsqueeze(0).to(device)

                    pred_tensor = pred_tensor * 2.0 - 1.0
                    target_tensor = target_tensor * 2.0 - 1.0
                    lpips_sum += lpips_metric(pred_tensor, target_tensor).item()
                    val_images += 1

        val_batches = max(len(valid_loader), 1)
        val_l1 = val_l1_sum / val_batches
        val_psnr = psnr_sum / max(val_images, 1)
        val_ssim = ssim_sum / max(val_images, 1)
        val_lpips = lpips_sum / max(val_images, 1)

        history["train_loss"].append(train_loss)
        history["val_L1"].append(val_l1)
        history["val_PSNR"].append(val_psnr)
        history["val_SSIM"].append(val_ssim)
        history["val_LPIPS"].append(val_lpips)

        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)


        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"train L1={train_loss / len(train_loader):.4f}, "
            f"valid L1={val_l1:.4f}"
        )

        if val_l1 < best_valid_loss:
            best_valid_loss = val_l1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), CHECKPOINT)
            print(f"Saved best model to {CHECKPOINT}")
        else:
            epochs_without_improvement += 1
            print(
                f"No validation improvement for "
                f"{epochs_without_improvement}/{patience} epoch(s)"
            )

        if epochs_without_improvement >= patience:
            print(f"Early stopping after epoch {epoch + 1}.")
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

    for batch_idx, (x, _target_ab) in enumerate(test_loader):
        x = x.to(device)
        pred_ab = model(x)

        # Convert normalized model output back to Lab units.
        L = x[0, 0].cpu().numpy() * 50.0 + 50.0
        ab = pred_ab[0].cpu().numpy() * 110.0

        # Preserve user/automatic hint colors exactly.
        hint_mask = x[0, 3].cpu().numpy() > 0.5
        hint_ab = x[0, 1:3].cpu().numpy() * 110.0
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
        plt.imsave("outputs/colorized.png", rgb)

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
    args = parser.parse_args()

    train_image_paths = np.asarray(sorted(C_TRAIN_PATH_IMAGES.iterdir()))
    train_image_paths = np.concatenate([train_image_paths, sorted(IMAGENET_TRAIN_PATH.iterdir())])
    valid_image_paths = np.asarray(sorted(C_TEST_PATH_IMAGES.iterdir()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(device)

    if args.test:
        if not CHECKPOINT.exists():
            raise FileNotFoundError(
                f"No checkpoint found at {CHECKPOINT}. Run with --retrain first."
            )

        model.load_state_dict(torch.load(CHECKPOINT, map_location=device))

        test_dataset = MyDataset([args.test], split="test")
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        run_test(model, test_loader, device)

    elif args.retrain:
        train_dataset = MyDataset(train_image_paths, split="train", n_aug=1)
        valid_dataset = MyDataset(valid_image_paths, split="valid")

        train_loader = DataLoader(
            train_dataset, batch_size=8, shuffle=True, num_workers=0
        )
        valid_loader = DataLoader(
            valid_dataset, batch_size=8, shuffle=False, num_workers=0
        )
        train_model(model, train_loader, valid_loader, device, epochs=20)

if __name__ == "__main__":
    main()
