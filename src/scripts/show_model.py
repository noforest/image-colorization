import os
from preprocessing import MyDataset, denormalize_test_image
from scripts.to_lab import convert_to_rgb
import torch
from skimage import io, color
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import torchvision.transforms.functional as F
from hints import *
from utils import add_copy_button

def predict(model, image_path, clicks, colors=None, device="cpu", img_rgb=None):
    """
    clicks : [(y, x), ...] en coordonnées de l'image d'origine
    colors : None ou [(a, b) Lab ou None, ...] aligné sur clicks
    Renvoie (entrée avec clics en RGB, prédiction RGB, ab prédit pleine résolution (H, W, 2)).
    """
    if img_rgb is None:
        img_rgb = io.imread(image_path)[..., :3]
    L_orig = color.rgb2lab(img_rgb[..., :3])[..., 0:1].astype(np.float32)

    x, _ = MyDataset([image_path], split="test", click_user=clicks, click_colors=colors)[0]
    img_L = x[0:1]

    x_in = denormalize_test_image(x[:-1], img_rgb.shape).permute(1, 2, 0).numpy()
    x_in[..., 0:1] = L_orig
    input_rgb = convert_to_rgb(x_in)

    model.eval()
    with torch.no_grad():
        y_hat = model(x.unsqueeze(0).to(device)).squeeze(0).cpu()

    pred = denormalize_test_image(torch.cat([img_L, y_hat], dim=0), img_rgb.shape).permute(1, 2, 0).numpy()
    pred[..., 0:1] = L_orig
    return input_rgb, convert_to_rgb(pred), pred[..., 1:3].copy()

def show_image(model, image_path, device, test=False, show_hints=False, save_path=None):

    img_rgb = io.imread(image_path)[..., :3]

    if test:
        clicks, colors = auto_clicks(image_path), None
    else:
        clicks = get_clicks(image_path)
        if clicks is None:
            print("Place les clics sur la figure, puis relance cette cellule (supprimer le JSON dans clicks/ pour refaire).")
            return
        colors = [None if c is None else rgb_to_ab(c) for c in load_clicks(image_path)[1]]

    x_wo_mask_rgb, img_pred_rgb, _ = predict(model, image_path, clicks, colors, device, img_rgb)

    # 4. Tracer les 3 figures
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    titles = [
        f"Image d'origine {img_rgb.shape[:-1]}",
        f"Entrée avec qlq points de couleurs {x_wo_mask_rgb.shape[:-1]}",
        f"Image prédite colorisée {img_pred_rgb.shape[:-1]}",
    ]
    images = [img_rgb, x_wo_mask_rgb, img_pred_rgb]

    for i in range(len(axes)):
        axes[i].imshow(images[i])
        axes[i].set_title(titles[i], fontsize=9)
        axes[i].axis("off")

        if i == 1 and show_hints:   # ronds sur l'entrée, prédiction laissée propre
            ys, xs = zip(*clicks)
            axes[i].scatter(xs, ys, s=200, facecolors="none", edgecolors="red", linewidths=1.5)

    plt.suptitle(os.path.basename(image_path))
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    add_copy_button(fig)
    return images, clicks


def show_metrics(history):
    """
    - history de fit()  : listes (1 valeur par epoch) => courbes, train & valid superposées pour la loss
    - results de test() : {"test_loss": .., "psnr": .., ...} => une barre par métrique avec sa valeur
    Chaque subplot a sa propre échelle (sinon PSNR ~25 écraserait SSIM ~0.9).
    """
    # titre + 1 ligne d'explication (affichée sur chaque plot)
    titles = {"loss":  "L1 loss (lower is better)",
              "psnr":  "PSNR en dB (higher is better)\n"
                       "fidélité pixel à pixel (basé sur MSE)",
              "ssim":  "SSIM (higher is better, max 1)\n"
                       "similarité de structure : contrastes, textures, contours",
              "lpips": "LPIPS (lower is better, 0 = identique)\n"
                       "distance perçue par un réseau (AlexNet), proche de l'oeil humain"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = dict(zip(titles, axes.flat))

    if "train_loss" in history:         # ---- fit() : courbes
        epochs = range(1, len(history["train_loss"]) + 1)
        ax["loss"].plot(epochs, history["train_loss"], marker="o", label="train")
        ax["loss"].plot(epochs, history["val_loss"], marker="o", label="valid")
        ax["loss"].legend()
        for k in ("psnr", "ssim", "lpips"):
            ax[k].plot(epochs, history[f"val_{k}"], marker="o", label="valid")
        for a in ax.values():
            a.set_xlabel("epoch")
            a.xaxis.set_major_locator(MaxNLocator(integer=True))   # epochs entières (pas 1.25, 1.5...)
        fig.suptitle("Courbes d'entraînement")

    else:                               # ---- test() : une barre par métrique
        for k, a in ax.items():
            key = "test_loss" if k == "loss" else k
            bars = a.bar(["modèle"], [history[key]], width=0.4)
            a.bar_label(bars, fmt="%.3f")
            a.margins(y=0.15)           # place pour l'étiquette au-dessus de la barre
        fig.suptitle("Métriques de test")

    for k, a in ax.items():
        a.set_title(titles[k], fontsize=10)
        a.grid(alpha=0.3)

    fig.tight_layout()
    plt.show()
    add_copy_button(fig)
