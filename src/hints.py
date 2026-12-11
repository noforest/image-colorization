import torch
import json
import sys
import numpy as np
from pathlib import Path
from utils import ROOT_DIR
import matplotlib.pyplot as plt
from skimage import io, color
from skimage.segmentation import felzenszwalb
from scipy import ndimage as ndi
from collections import Counter
import random


CLICKS_DIR = ROOT_DIR / "clicks"   # hors de data/ pour être versionné

def make_hints(ab, points, s=3, colors=None):
    """
    ab : (2, H, W) normalisé, points : [(y, x), ...]
    colors : None ou liste alignée sur points de (a, b) NORMALISÉS (/110) ou None.
             None -> couleur moyenne de la vérité autour du point (comportement d'origine).
    Renvoie ab_hint (2, H, W) et masque (1, H, W).
    """
    _, H, W = ab.shape
    ab_hint = torch.zeros_like(ab)
    masque = torch.zeros(1, H, W)
    for i, (y, x) in enumerate(points):
        y0, y1 = max(y - s, 0), min(y + s + 1, H)
        x0, x1 = max(x - s, 0), min(x + s + 1, W)
        c = None if colors is None else colors[i]
        if c is None:
            ab_hint[:, y0:y1, x0:x1] = ab[:, y0:y1, x0:x1].mean(dim=(1, 2), keepdim=True)
        else:
            ab_hint[:, y0:y1, x0:x1] = torch.tensor(c, dtype=ab.dtype).view(2, 1, 1)
        masque[:, y0:y1, x0:x1] = 1
    return ab_hint, masque



def clicks_file(image_path):
    return CLICKS_DIR / f"{Path(image_path).stem}.json"

def rgb_to_ab(rgb):
    """(r, g, b) en 0-255 -> (a, b) en unités Lab (non normalisées)."""
    lab = color.rgb2lab(np.array(rgb, dtype=np.float64).reshape(1, 1, 3) / 255.0)
    return float(lab[0, 0, 1]), float(lab[0, 0, 2])


def load_clicks(image_path):
    """
    Renvoie (points, rgbs). Ancien format [y, x] -> rgb = None.
    Nouveau format {"y":.., "x":.., "rgb":[r,g,b]}.
    """
    f = clicks_file(image_path)
    if not f.exists():
        return [], []
    pts, rgbs = [], []
    for p in json.loads(f.read_text()):
        if isinstance(p, dict):
            pts.append((int(p["y"]), int(p["x"])))
            rgbs.append(p.get("rgb"))
        else:
            pts.append((int(p[0]), int(p[1])))
            rgbs.append(None)
    return pts, rgbs


def save_clicks(image_path, points, rgbs):
    CLICKS_DIR.mkdir(exist_ok=True)
    data = [{"y": int(y), "x": int(x), "rgb": [int(v) for v in c]}
            for (y, x), c in zip(points, rgbs)]
    clicks_file(image_path).write_text(json.dumps(data))

def pick_clicks(image_path, n=10):
    """
    Saisie des clics SANS bloquer le kernel (pour Jupyter + %matplotlib widget, ex. en SSH).
    plt.ginput bloque le kernel alors que les clics ipympl doivent justement être traités
    par ce kernel => interblocage, ginput ne rend jamais la main.
    Ici un callback enregistre le JSON à chaque clic : clic gauche = ajouter, clic droit = annuler.
    """
    from IPython import get_ipython
    get_ipython().run_line_magic("matplotlib", "widget")   # seul cas qui a besoin d'une figure cliquable
    f = clicks_file(image_path)
    CLICKS_DIR.mkdir(exist_ok=True)
    pts = []
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(io.imread(image_path, as_gray=True), cmap="gray")
    ax.axis("off")
    ax.set_title(f"0/{n} clics - gauche : ajouter, droit : annuler")
    marks = []

    def on_click(ev):
        if ev.inaxes is not ax or ev.xdata is None:
            return
        if ev.button == 3 and pts:
            pts.pop()
            marks.pop().remove()
        elif ev.button == 1 and len(pts) < n:
            pts.append((int(ev.ydata), int(ev.xdata)))
            marks.append(ax.plot(ev.xdata, ev.ydata, "r+", ms=12, mew=2)[0])
        else:
            return
        f.write_text(json.dumps(pts))
        fin = " - terminé, relance la cellule suivante" if len(pts) == n else ""
        ax.set_title(f"{len(pts)}/{n} clics{fin}")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()
    return pts


def get_clicks(image_path, n=10):
    """Renvoie les clics enregistrés, ou None si on vient de lancer la saisie dans Jupyter."""
    f = clicks_file(image_path)
    if f.exists():
        return load_clicks(image_path)[0]
    if "ipykernel" in sys.modules:   # Jupyter : saisie non bloquante, on relancera après
        pick_clicks(image_path, n)
        return None
    # script lancé dans un terminal avec un affichage (TkAgg/QtAgg) : ginput marche
    plt.imshow(io.imread(image_path, as_gray=True), cmap="gray")
    plt.title(f"{n} clics max - clic droit : annuler, Entrée : terminer")
    pts = [(int(y), int(x)) for x, y in plt.ginput(n, timeout=0)]
    plt.close()
    CLICKS_DIR.mkdir(exist_ok=True)
    f.write_text(json.dumps(pts))
    return pts


def auto_clicks(image_path, n=10, epsion=0.0, gaussian=False):
    """
    Renvoie [(y, x), ...] : le centre des n plus grands segments Felzenszwalb de l'image.
    Epsilon Greedy: avec facteur espilon, on choisis une point random de distribution uniforme
    Gaussian: si true les points random sont choisi d'une distribution gausienne, si false on suit une distribution uniforme
    nous avons pas tester l'effet de clics random (independament de la distribution) dans nos testes, c'est pour ça qu'on a laisser epsilon=0.0
    en valeur par default
    """
    img = io.imread(image_path)[..., :3]     # segmentation EN COULEUR (en gris, bleu et beige de même luminosité se confondent)
    H, W = img.shape[:2]
    segments = felzenszwalb(img, scale=300, sigma=0.8, min_size=int(0.002 * H * W))

    segments_sizes = Counter(segments.flatten())

    points = []
    for _ in range(n):
        if random.random() < epsion:
            if not gaussian:
                points.append((random.randint(0, H), random.randint(0, W)))
            else:
                mu = 1/2 * np.array([H, W])
                Sigma = np.array([[(H/4)**2 , 0], [0, (W/4)**2]])
                points.append(np.random.default_rng().multivariate_normal(mu, Sigma))

    for label, _ in segments_sizes.most_common():
        if len(points) == n:
            break
        # point le plus loin du bord du segment
        dist = ndi.distance_transform_edt(np.pad(segments == label, 1))[1:-1, 1:-1]   # pad : bord image = bord segment
        points.append(np.unravel_index(dist.argmax(), dist.shape))

    points = [(int(x), int(y)) for x, y in points]


    return points
