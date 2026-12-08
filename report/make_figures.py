"""Génère les figures du rapport dans report/figures/, lisibles à la largeur d'une colonne.

Lancer depuis la racine du dépôt : python report/make_figures.py [--history model<date>_history.json]

- unet, clics, champ_receptif : redessinés sans titre incrusté (le texte va dans la légende LaTeX).
- exemples A/B, MSE/L1 : panneaux découpés dans les captures de presentation/slides_based_on_google_slides.pptx.
- metriques : panneaux découpés dans presentation/figures/metriques.png.
- courbes du modèle B : tracées depuis un historique au format de UNet.fit(). Par défaut,
  figures/courbes_B_history_numerisee.json, relevé point par point sur la capture des slides
  (le JSON d'origine n'est pas sur cette machine). Passer --history pour utiliser le vrai.
"""
import argparse
import io as pyio
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image
from pptx import Presentation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = HERE / "figures"
sys.path.insert(0, str(ROOT / "presentation"))
from make_slides import RF4, make_hints, auto_clicks  # noqa: E402

plt.rcParams.update({"font.size": 14})


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- schémas redessinés
def fig_unet():
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.set_xlim(-0.2, 7.2)
    ax.set_ylim(-0.5, 5.0)
    ax.axis("off")
    w, h = 1.35, 0.8
    ch, size = [64, 128, 256, 512], [256, 128, 64, 32]
    ys = [4.0, 3.0, 2.0, 1.0]

    def box(x, y, txt, col):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03",
                                    fc=col, ec="black", lw=1))
        ax.text(x, y, txt, ha="center", va="center", fontsize=14, linespacing=1.1)

    def arrow(x0, y0, x1, y1, col, ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=col, lw=2.2, ls=ls))

    xl, xr, dx = 1.0, 6.0, 0.42
    for i, (c, s, y) in enumerate(zip(ch, size, ys)):
        box(xl + i * dx, y, f"{c}\n{s}²", "#cfe2f3")
        box(xr - i * dx, y, f"{c}\n{s}²", "#d9ead3")
        arrow(xl + i * dx + w / 2 + 0.05, y, xr - i * dx - w / 2 - 0.05, y, "gray", "--")
        if i < 3:
            arrow(xl + i * dx, y - h / 2 - 0.03, xl + (i + 1) * dx, ys[i + 1] + h / 2 + 0.03, "#cc0000")
            arrow(xr - (i + 1) * dx, ys[i + 1] + h / 2 + 0.03, xr - i * dx, y - h / 2 - 0.03, "#38761d")
    box(3.5, 0.0, "1024\n16²", "#fff2cc")
    arrow(xl + 3 * dx, ys[3] - h / 2 - 0.03, 3.5 - w / 2, 0.0, "#cc0000")
    arrow(3.5 + w / 2, 0.0, xr - 3 * dx, ys[3] - h / 2 - 0.03, "#38761d")
    ax.text(xl, 4.75, "entrée : 4 canaux", ha="center", va="center", fontsize=14)
    ax.text(xr, 4.75, "sortie : a, b", ha="center", va="center", fontsize=14)
    save(fig, "unet.png")


def coffee_256():
    from skimage import data, transform
    return (transform.resize(data.coffee(), (256, 384), anti_aliasing=True) * 255).astype(np.uint8)


def fig_clics():
    import torch
    from skimage import color, io
    rgb = coffee_256()
    path = FIG / "_coffee_256.png"
    io.imsave(path, rgb)
    lab = torch.from_numpy(color.rgb2lab(rgb).astype(np.float32)).permute(2, 0, 1)
    pts = auto_clicks(path, n=10)
    path.unlink()
    ab_hint, masque = make_hints(lab[1:] / 110, pts)
    vis = lab.clone()
    vis[1:] = ab_hint * 110
    imgs = [lab[0].numpy(), color.lab2rgb(vis.permute(1, 2, 0).numpy()), masque[0].numpy()]
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.75), gridspec_kw={"wspace": 0.03})
    for a, im in zip(axes, imgs):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None)
        a.axis("off")
    ys, xs = zip(*pts)
    axes[1].scatter(xs, ys, s=220, facecolors="none", edgecolors="red", linewidths=2.5)
    save(fig, "clics.png")


def fig_champ_receptif():
    from skimage import data, transform
    big = transform.resize(data.coffee(), (678, 1020), anti_aliasing=True)
    small = transform.resize(data.coffee(), (256, 385), anti_aliasing=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"wspace": 0.04})
    for a, im in zip(axes, (big, small)):
        H, W = im.shape[:2]
        cy, cx = H // 2, W // 2
        a.imshow(im)
        a.add_patch(Rectangle((cx - RF4 / 2, cy - RF4 / 2), RF4, RF4, fill=False, ec="red", lw=4))
        a.plot(cx, cy, "r+", ms=22, mew=4)
        a.set_xlim(0, W)
        a.set_ylim(H, 0)
        a.axis("off")
    save(fig, "champ_receptif.png")


# ---------------------------------------------------------------- courbes d'apprentissage
def fig_courbes(history_path):
    h = json.loads(Path(history_path).read_text())
    ep = np.arange(1, len(h["train_loss"]) + 1)
    best = len(ep) - 10    # early stopping, patience 10 : meilleure epoch = dernière - 10
    plt.rcParams.update({"font.size": 17})
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), sharex=True)
    specs = [(axes[0, 0], "Perte L1", [("train_loss", "entraînement", "C0"), ("val_loss", "validation", "C1")]),
             (axes[0, 1], "PSNR (dB) ↑", [("val_psnr", None, "C1")]),
             (axes[1, 0], "SSIM ↑", [("val_ssim", None, "C1")]),
             (axes[1, 1], "LPIPS ↓", [("val_lpips", None, "C1")])]
    for a, ylabel, series in specs:
        for key, label, col in series:
            a.plot(ep, h[key], color=col, lw=2, label=label)
        a.axvline(best, color="gray", ls="--", lw=1.5)
        a.set_ylabel(ylabel)
        a.grid(alpha=0.3)
        a.locator_params(axis="y", nbins=4)
    axes[0, 0].legend(fontsize=16, frameon=False)
    for a in axes[1]:
        a.set_xlabel("epoch")
    fig.tight_layout(h_pad=0.4, w_pad=0.8)
    save(fig, "courbes_B.png")
    plt.rcParams.update({"font.size": 14})


# ---------------------------------------------------------------- panneaux découpés
def panels(img, min_frac=0.5, min_gap=6):
    """Découpe une figure matplotlib (fond blanc, images côte à côte) en ses panneaux image."""
    a = np.asarray(img.convert("RGB")).astype(int)
    ink = (a < 245).any(2)
    rows = np.where(ink.mean(1) > min_frac)[0]
    top, bottom = rows.min(), rows.max() + 1
    cols = np.where(ink[top:bottom].mean(0) > min_frac)[0]
    runs = np.split(cols, np.where(np.diff(cols) > min_gap)[0] + 1)
    return [img.crop((r[0], top, r[-1] + 1, bottom)) for r in runs if len(r) > 20]


def slide_images(pptx, slide_no):
    shapes = [s for s in Presentation(pptx).slides[slide_no - 1].shapes if s.shape_type == 13]
    shapes.sort(key=lambda s: (s.top, s.left))
    return [Image.open(pyio.BytesIO(s.image.blob)) for s in shapes]


def fig_panels():
    pptx = ROOT / "presentation" / "slides_based_on_google_slides.pptx"
    auto_a, auto_b = slide_images(pptx, 15)
    user_a, user_b = slide_images(pptx, 16)
    mse, l1 = slide_images(pptx, 18)
    orig, auto_in, pred_auto_a = panels(auto_a)
    _, _, pred_auto_b = panels(auto_b)
    _, user_in, pred_user_a = panels(user_a)
    _, _, pred_user_b = panels(user_b)
    out = {"ex_orig": orig, "ex_auto_in": auto_in, "ex_auto_A": pred_auto_a, "ex_auto_B": pred_auto_b,
           "ex_user_in": user_in, "ex_user_A": pred_user_a, "ex_user_B": pred_user_b}
    m_orig, m_in, m_pred = panels(mse)
    _, _, l1_pred = panels(l1)
    out |= {"loss_orig": m_orig, "loss_in": m_in, "loss_mse": m_pred, "loss_l1": l1_pred}
    for name, p in zip(["met_ref", "met_bruit", "met_flou", "met_decal"],
                       panels(Image.open(ROOT / "presentation" / "figures" / "metriques.png"))):
        out[name] = p
    for name, p in out.items():
        p.save(FIG / f"{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", default=FIG / "courbes_B_history_numerisee.json")
    args = parser.parse_args()
    FIG.mkdir(exist_ok=True)
    fig_unet()
    fig_clics()
    fig_champ_receptif()
    fig_courbes(args.history)
    fig_panels()
    print("figures écrites dans", FIG)
