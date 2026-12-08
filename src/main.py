#%%
from preprocessing import ROOT_DIR
from pathlib import Path
import argparse
from model import UNet, MODEL_SAVE_PATH
import torch
from scripts.show_model import show_image, show_metrics
from scripts.interactive import interactive_colorize
import sys
from utils import seed_everything
from IPython import get_ipython

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="réentraîne le modèle au lieu de charger le dernier .pt")
    parser.add_argument("--image", type=str, help="image que l'on veut afficher après entraînement")
    parser.add_argument("--load-model", type=str, help="poids du modèle qu'on veut utiliser")
    parser.add_argument("--test", action="store_true", help="Tester notre modèle avec les métriques PSNR, SSIM, LPIPS")
    parser.add_argument("--imagenet", action="store_true", help="avec --retrain : ajoute les images ImageNet (data/imagenet/train) au train")
    parser.add_argument("--overfit", type=int, metavar="N", help="test de bon fonctionnement : apprendre par coeur les N premières images du train puis les afficher")
    parser.add_argument("--interactive", action="store_true", help="interface : clic + ColorPicker, prédiction mise à jour à chaque clic (avec --image)")
    parser.add_argument("--fifth_layer", action="store_true", help="Active l'entraînement avec 5 couches -- option utilisable que pour train le modèle")

    if "ipykernel" in sys.modules:
        # inline : images PNG statiques, s'affichent toujours dans la fenêtre interactive (même en SSH).
        # Le mode widget (ipympl) n'est activé que dans pick_clicks, quand il faut cliquer sur l'image.
        get_ipython().run_line_magic("matplotlib", "inline")
        # args, _ = parser.parse_known_args(["--load-model", "data/model_weights/1_model20261117-1613.pt", "--image", "data/colored/test/0850x2.png"])  # TEST: tester image ici
        # args, _ = parser.parse_known_args(["--load-model", "data/model_weights/6_model_div2k_imagenet_1205-1638.pt", "--image", "data/colored/train/img_07998.jpg", "--test"])  # TEST: tester image ici
        # args, _ = parser.parse_known_args(["--overfit", "3"])  # TEST: tester image ici
        args, _ = parser.parse_known_args(["--load-model", "data/model_weights/6_model_div2k_imagenet_1205-1638.pt", "--image", "data/colored/test/0851x2.png", "--interactive"])
    else:
        args, _ = parser.parse_known_args()


    seed_everything()

    n_layers = 5 if args.fifth_layer else 4 # par défaut le nombre de couches est 4.
    model = UNet(in_channels=4, n_layers=n_layers).to(device)
    if args.overfit is not None:
        for path in model.fit_overfit(n_images=args.overfit, device=device):
            show_image(model, path, device, test=True, show_hints=True)   # mêmes clics auto qu'à l'entraînement
        sys.exit()
    if args.retrain:
        history = model.fit(imagenet=args.imagenet)
        show_metrics(history)
    else: # on prend le .pt le + récent
        pt_files = sorted(p for p in MODEL_SAVE_PATH.glob("*.pt") if "overfit" not in p.name)   # jamais le modèle de test d'overfit par défaut
        if args.load_model is not None:
            model_path = Path(args.load_model)
            if not model_path.is_absolute():
                model_path = ROOT_DIR / model_path
        elif pt_files:
            model_path = pt_files[-1]
        else:
            sys.exit("Aucun .pt trouvé: relancer avec --retrain")
        state = torch.load(model_path, map_location=device)
        # nb de couches lu dans les poids : pas besoin de --fifth_layer au chargement
        n_layers = 5 if any(k.startswith("downconv5.") for k in state) else 4
        model = UNet(in_channels=4, n_layers=n_layers).to(device)
        model.load_state_dict(state)

    if args.image is None and args.test:
        results = model.test(device)
        show_metrics(results)
    #%%
    if args.image is not None:
        image_path = Path(args.image)
        if not image_path.is_absolute():
            image_path = ROOT_DIR / image_path

        # show_image(model, image_path, device)
        if args.interactive:
                    interactive_colorize(model, image_path, device)
        else:
            show_image(model, image_path, device, test=args.test, show_hints=True)
# %%
