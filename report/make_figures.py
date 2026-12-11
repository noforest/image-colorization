"""Génère les figures du rapport dans report/figures/, lisibles à la largeur d'une colonne.

Lancer depuis la racine du dépôt : python report/make_figures.py [--history model<date>_history.json]

- unet, clics, champ_receptif : redessinés sans titre incrusté (le texte va dans la légende LaTeX).
- exemples A/B : inférence des modèles A et B (data/model_weights) sur data/colored/test/0853x2.png avec
  show_image, en clics automatiques puis avec les clics de clicks/0853x2.json. Figures complètes
  sauvées dans data/image_saved/, panneaux séparés dans report/figures/.
- MSE/L1 : même chose sur data/colored/test/0852x2.png avec les 10 clics automatiques, modèle 7
  (perte MSE) contre modèle 5 = A (perte L1), entraînés de la même façon.
- metriques : panneaux découpés dans presentation/figures/metriques.png.
- courbes du modèle B : tracées depuis son historique d'entraînement (format de UNet.fit()),
  data/model_weights/6_model_div2k_imagenet_1205-1638_history.json par défaut.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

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
    best = int(np.argmin(h["val_loss"])) + 1    # epoch dont les poids sont gardés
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


def to_pil(rgb):
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb)


def with_circles(img, clicks, r=30):
    from PIL import ImageDraw
    img = img.copy()
    draw = ImageDraw.Draw(img)
    for y, x in clicks:
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(255, 0, 0), width=7)
    return img


def fig_exemples(image, weights, modes, prefix):
    """Inférence de chaque modèle de weights ({nom: fichier .pt}) sur data/colored/test/<image>.

    modes : ("auto", True) pour les 10 clics automatiques, ("user", False) pour clicks/<image>.json.
    Panneaux sauvés en <prefix>_orig, <prefix>_<mode>_in (clics entourés), <prefix>_<mode>_<nom>.
    """
    import torch
    from model import UNet
    from scripts.show_model import show_image
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = ROOT / "data" / "colored" / "test" / image
    saved = ROOT / "data" / "image_saved"
    saved.mkdir(parents=True, exist_ok=True)
    for name, w in weights.items():
        if w.endswith(".pth"):   # modèle C : ResNet34 pré-entraîné (smp), entrée convertie en RGB
            from pretrained_encoder import load_lab_input
            model = load_lab_input(ROOT / "data" / "model_weights" / w, device)
        else:
            state = torch.load(ROOT / "data" / "model_weights" / w, map_location=device)
            n_layers = 5 if any(k.startswith("downconv5.") for k in state) else 4   # comme main.py
            model = UNet(in_channels=4, n_layers=n_layers).to(device)
            model.load_state_dict(state)
        for mode, test in modes:
            stem = f"{Path(image).stem}_{mode}_{name}_figure"
            (orig, inp, pred), clicks = show_image(model, path, device, test=test, show_hints=True,
                                                    save_path=saved / f"{stem}.png")
            for key, im in (("orig", to_pil(orig)), (f"{mode}_in", with_circles(to_pil(inp), clicks)),
                            (f"{mode}_{name}", to_pil(pred))):
                im.save(FIG / f"{prefix}_{key}.png")
                im.save(saved / f"{Path(image).stem}_{key}.png")


def fig_propagation(image="0850x2.png", click=(300, 400), red=(255, 0, 0)):
    """Un seul clic sur le wagon, couleur réelle puis rouge imposé, modèles A et B."""
    import torch
    from model import UNet
    from scripts.show_model import predict
    from hints import rgb_to_ab
    path = ROOT / "data" / "colored" / "test" / image
    for name, w in {"A": "5_model_div2k_1203-1937.pt", "B": "6_model_div2k_imagenet_1205-1638.pt"}.items():
        model = UNet(in_channels=4)
        model.load_state_dict(torch.load(ROOT / "data" / "model_weights" / w, map_location="cpu"))
        for mode, colors in (("reel", None), ("rouge", [rgb_to_ab(red)])):
            inp, pred, _ = predict(model, path, [click], colors)
            with_circles(to_pil(inp), [click]).save(FIG / f"prop_{mode}_in.png")
            to_pil(pred).save(FIG / f"prop_{mode}_{name}.png")


def fig_panels():
    out = {}
    for name, p in zip(["met_ref", "met_bruit", "met_flou", "met_decal"],
                       panels(Image.open(ROOT / "presentation" / "figures" / "metriques.png"))):
        out[name] = p
    for name, p in out.items():
        p.save(FIG / f"{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", default=ROOT / "data" / "model_weights" / "6_model_div2k_imagenet_1205-1638_history.json")
    args = parser.parse_args()
    FIG.mkdir(exist_ok=True)
    fig_unet()
    fig_clics()
    fig_champ_receptif()
    fig_courbes(args.history)
    fig_panels()
    fig_exemples("0853x2.png", {"A": "5_model_div2k_1203-1937.pt", "B": "6_model_div2k_imagenet_1205-1638.pt"},
                 (("auto", True), ("user", False)), prefix="ex")
    fig_exemples("0852x2.png", {"mse": "7_model_div2k_MSE_1206-1626.pt", "l1": "5_model_div2k_1203-1937.pt"},
                 (("auto", True),), prefix="loss")
    fig_exemples("0853x2.png", {"D": "9_model_D_unet_5_couches.pt"}, (("auto", True), ("user", False)), prefix="ex")
    fig_exemples("0853x2.png", {"C": "pretrained_unet_rgb.pth"}, (("auto", True),), prefix="ex")
    fig_propagation()
    print("figures écrites dans", FIG)
