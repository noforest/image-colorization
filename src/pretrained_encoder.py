import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange
from skimage.color import lab2rgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from preprocessing import MyDataset, C_TRAIN_PATH_IMAGES, C_TEST_PATH_IMAGES, IMAGENET_TRAIN_PATH, DATA_DIR

CHECKPOINT = DATA_DIR / "checkpoints"

CHECKPOINT.mkdir(exist_ok=True)


def build_model(device):
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=4,
        classes=2,
        activation=None,
    ).to(device)
    return model


def train_model(model, train_loader, valid_loader, device, epochs=20):
    for param in model.encoder.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-3,
    )
    show_model(model)

    criterion = nn.L1Loss()

    for epoch in trange(epochs):
        model.train()
        train_loss = 0.0

        for x, target_ab in train_loader:
            x = x.to(device, non_blocking=True)
            target_ab = target_ab.to(device, non_blocking=True)

            pred_ab = model(x)
            loss = criterion(pred_ab, target_ab)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for x, target_ab in valid_loader:
                x = x.to(device, non_blocking=True)
                target_ab = target_ab.to(device, non_blocking=True)
                valid_loss += criterion(model(x), target_ab).item()

        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"train L1={train_loss / len(train_loader):.4f}, "
            f"valid L1={valid_loss / len(valid_loader):.4f}"
        )

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT)
    print(f"Saved model parameters to {CHECKPOINT}")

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
