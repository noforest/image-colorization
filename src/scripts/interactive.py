import sys
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython import get_ipython
from IPython.display import display
from skimage import io, color

from hints import save_clicks, rgb_to_ab
from scripts.show_model import predict

HIT_RADIUS = 0.03    # clic à moins de 3 % du grand côté d'une croix = modifier cette croix

def _hex_to_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))

def interactive_colorize(model, image_path, device, max_clicks=10):
    """
    Clic gauche sur le panneau « Prédiction » : ajoute un clic de la couleur du ColorPicker,
    ou recolore la croix la plus proche si on clique dessus (10 clics max).
    Panneaux : image de référence (couleur) | entrée du modèle | prédiction (cliquable)
    """
    if "ipykernel" in sys.modules:
        get_ipython().run_line_magic("matplotlib", "widget")

    image_path = str(image_path)
    img_rgb = io.imread(image_path)[..., :3]
    H, W = img_rgb.shape[:2]
    gray = color.rgb2gray(img_rgb)

    # état
    points, rgbs = [], []
    state = {"sel": None, "pred": None}

    # widgets
    picker = widgets.ColorPicker(description="Couleur", value="#d02020", layout=widgets.Layout(width="200px"))
    btn_undo = widgets.Button(description="Annuler dernier clic")
    btn_clear = widgets.Button(description="Tout effacer")
    btn_ok = widgets.Button(description="Valider", button_style="success")
    display(widgets.HBox([picker, btn_undo, btn_clear, btn_ok]))

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    ax_ref, ax_in, ax_pred = axes
    ax_ref.imshow(img_rgb)                                   # image de référence en couleur
    ax_in.imshow(gray, cmap="gray", vmin=0, vmax=1)          # entrée en gris, sans les carrés d'indices
    im_pred = ax_pred.imshow(np.zeros((H, W, 3)))
    for a, t in zip(axes, ["Image de référence", "Entrée du modèle", "Prédiction du modèle"]):
        a.set_title(t, fontsize=10)
        a.axis("off")
    scatters = [ax_pred.scatter([], [], s=90, edgecolors="white", linewidths=1.5)]

    def colors_ab():
        return [rgb_to_ab(c) for c in rgbs]

    def refresh():
        inp, pred, _ = predict(model, image_path, points, colors_ab(), device, img_rgb)
        shown = pred if points else inp
        state["pred"] = shown
        im_pred.set_data(shown)
        if points:
            offs = np.array([(x, y) for y, x in points])
            fcs = np.array(rgbs) / 255.0
        else:
            offs, fcs = np.empty((0, 2)), np.empty((0, 3))
        for sc in scatters:
            sc.set_offsets(offs)
            sc.set_facecolors(fcs)
        fig.suptitle(f"{len(points)}/{max_clicks} clics - clique sur l'image « Prédiction du modèle »", color="black")
        save_clicks(image_path, points, rgbs)
        fig.canvas.draw_idle()

    def current_rgb():
        return _hex_to_rgb(picker.value)

    def on_click(ev):
        if ev.inaxes is not ax_pred or ev.xdata is None:   # clics acceptés uniquement sur la prédiction
            return
        if getattr(fig.canvas.toolbar, "mode", ""):        # zoom / pan actif : on ne pose pas de clic
            return
        if ev.button != 1:                                  # seul le clic gauche est pris en compte
            return
        y, x = int(ev.ydata), int(ev.xdata)
        hit = None
        if points:
            d = [np.hypot(y - py, x - px) for py, px in points]
            if min(d) < HIT_RADIUS * max(H, W):
                hit = int(np.argmin(d))
        if hit is not None:                                 # on a cliqué sur une croix existante
            rgbs[hit] = current_rgb()
            state["sel"] = hit
        elif len(points) < max_clicks:                      # nouveau clic
            points.append((y, x)); rgbs.append(current_rgb())
            state["sel"] = len(points) - 1
        else:                                               # limite atteinte
            fig.suptitle(f"Limite de {max_clicks} clics atteinte : clique sur une croix pour la recolorer\n"
                         f"ou clique sur « Valider » pour voir le rendu final sans les points", 
                         color="red")
            fig.canvas.draw_idle()
            return
        refresh()

    def on_picker(change):
        if state["sel"] is not None:
            rgbs[state["sel"]] = current_rgb()
            refresh()

    def on_undo(_):
        if points:
            points.pop(); rgbs.pop()
            state["sel"] = len(points) - 1 if points else None
            refresh()

    def on_clear(_):
        points.clear(); rgbs.clear()
        state["sel"] = None
        refresh()

    def on_validate(_):
        if state["pred"] is None or not points:
            return
        points.clear(); rgbs.clear()          # on retire les clics...
        state["sel"] = None
        im_pred.set_data(state["pred"])       # ...mais l'image colorisée reste affichée
        for sc in scatters:                   # plus de croix
            sc.set_offsets(np.empty((0, 2)))
            sc.set_facecolors(np.empty((0, 3)))
        fig.suptitle(f"Prédiction validée - 0/{max_clicks} clics",
                     color=plt.rcParams["text.color"])
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    picker.observe(on_picker, names="value")
    btn_undo.on_click(on_undo)
    btn_clear.on_click(on_clear)
    btn_ok.on_click(on_validate)

    refresh()
    plt.show()