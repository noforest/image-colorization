from torch.utils.data import Dataset
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from skimage import io, color
import numpy as np
import math
from pathlib import Path
from hints import make_hints, auto_clicks
from utils import ROOT_DIR

DATA_DIR = ROOT_DIR / "data"
C_TRAIN_PATH_IMAGES = DATA_DIR / "colored" / "train"
C_TEST_PATH_IMAGES = DATA_DIR / "colored" / "test"
IMAGENET_TRAIN_PATH = DATA_DIR / "imagenet" / "train"
RESIZE = 256        # côté court : le crop 256 garde ~toute l'image => n clics par crop ≈ n clics par image
SIZE_CROP = 256

def resized_shape(h, w, size=RESIZE):
    """Taille (H, W) produite par transforms.Resize(size) : le petit côté passe à size."""
    if h <= w:
        return size, int(size * w / h)
    return int(size * h / w), size


def denormalize_test_image(img_tensor: torch.Tensor, shape_original) -> torch.Tensor:

    """
    L  = (lab[0:1] + 1.0) * 50.0  # [0,100] <- [-1,1]
    ab = lab[1:3] * 110.0

    - img_tensor a été redimensionnée par Resize(RESIZE) puis "arrondie" au multiple de 32
    supérieur par PadToMultiple(32) ==> on enlève le padding puis on remet à la taille d'origine
    - shape_original est tirée d'un NDArray donc de la forme (H, W, ..)
    """

    h_r, w_r = resized_shape(shape_original[0], shape_original[1])
    img_tensor = img_tensor[..., :h_r, :w_r]            # enlève le padding de PadToMultiple
    img_tensor = torch.nn.functional.interpolate(        # annule le Resize
        img_tensor.unsqueeze(0), size=tuple(shape_original[:2]),
        mode="bilinear", align_corners=False).squeeze(0)

    img_L = (img_tensor[0:1] + 1.0) * 50.0
    img_ab = img_tensor[1:3] * 110.0

    return torch.cat([img_L, img_ab], dim=0)


class PadToMultiple(transforms.Pad):
    """Pad à droite et en bas jusqu'au multiple de m suivant."""
    def __init__(self, m=8, fill=0, padding_mode="reflect"):
        super().__init__(padding=0, fill=fill, padding_mode=padding_mode)
        self.m = m

    def forward(self, img):
        h, w = img.shape[-2], img.shape[-1]

        if h % self.m != 0:
            pad_h = self.m - (h % self.m)   # combien de px à rajouter pour que ce soit un multiple de m
        else:
            pad_h = 0                       # si multiple de 8 alors ne pas rajouter de padding inutile

        if w % self.m != 0:
            pad_w = self.m - (w % self.m)
        else:
            pad_w = 0

        self.padding = (0, 0, pad_w, pad_h)   # (gauche, haut, droite, bas)
        return F.pad(img, self.padding, self.fill, self.padding_mode)



class MyDataset(Dataset):
    def __init__(self, image_paths, split="train", n_aug=0, click_user=None, n_clicks=10, p_geom=1/8, click_colors=None):
        self.image_paths = image_paths
        self.n_aug = n_aug
        self.split = split
        self.click_user = click_user  # inférence : clics de l'utilisateur [(y, x), ...]
        self.click_colors = click_colors
        self.n_clicks = n_clicks      # test : nombre de clics auto
        self.p_geom = p_geom          # train / valid : paramètre de la géométrique

        # L [0,100] -> [-1,1], ab -> ~[-1,1]
        normalize = transforms.Normalize(
                mean=(50.0, 0.0, 0.0),
                std=(50.0, 110.0, 110.0),
                )

        if split == "train":
            self.base_transform = transforms.Compose([
                transforms.Resize(RESIZE),
                transforms.RandomCrop(SIZE_CROP),
                normalize,
                ])

            # flip seulement : à RESIZE = 256, pas la place pour un crop 320 avant rotation
            self.aug_transform = transforms.Compose([
                transforms.Resize(RESIZE),
                transforms.RandomCrop(SIZE_CROP),
                transforms.RandomHorizontalFlip(),
                normalize,
                ])

        elif split == "valid":
            self.base_transform = transforms.Compose([
                transforms.Resize(RESIZE),
                transforms.CenterCrop(SIZE_CROP),
                normalize,
                ])

            self.aug_transform = None

        else:
            self.base_transform = transforms.Compose([
                transforms.Resize(RESIZE),
                PadToMultiple(32),      # 2^5 : jusqu'à 5 MaxPool dans le UNet (marche aussi pour 4)
                normalize,
                ])

            self.aug_transform = None



    def __len__(self):
        return len(self.image_paths) * (1 + self.n_aug)

    def __getitem__(self, index):
        n = len(self.image_paths)
        real_index = index % n          # quelle image
        is_aug = index >= n             # originale ou copie augmentée

        img = io.imread(self.image_paths[real_index])
        img_LAB = color.rgb2lab(img).astype(np.float32)
        img_LAB = torch.from_numpy(img_LAB).permute(2, 0, 1)   # (3, H, W)
        H0, W0 = img_LAB.shape[-2:]                             # taille avant Resize

        transform = self.aug_transform if (is_aug and self.split == "train") else self.base_transform
        img_LAB = transform(img_LAB)

        img_L = img_LAB[0:1] # entrée
        img_A = img_LAB[1:2] # vérité
        img_B = img_LAB[2:3] # vérité

        ab = torch.cat([img_A, img_B], dim=0)
        _, H, W = img_L.shape
        colors = None   # None = moyenne de la vérité sous chaque clic (train / valid / auto_clicks)

        # clics à l'inférence / test
        if self.click_user is not None or self.split == "test":
            # clics en coordonnées de l'image d'origine -> image redimensionnée
            points = self.click_user if self.click_user is not None \
                else auto_clicks(self.image_paths[real_index], n=self.n_clicks)
            h_r, w_r = resized_shape(H0, W0)
            points = [(min(int(y * h_r / H0), h_r - 1), min(int(x * w_r / W0), w_r - 1))
                      for y, x in points]

            if self.click_user is not None and self.click_colors is not None:
                colors = [None if c is None else (c[0] / 110.0, c[1] / 110.0) for c in self.click_colors]

        # clics dans le train / validation
        else:
            # Clics simulés (Zhang 2017), position uniforme dans le crop, jamais 0 clic.
            # n = 1 + géom(p) : ~1/p clics par crop en moyenne (p = 1/8 => ~8, cohérent avec
            # 10 clics sur l'image entière au test, puisque le crop 256 couvre ~toute l'image).
            # valid : graine fixe => val loss comparable d'une epoch à l'autre.
            g = None if self.split == "train" else torch.Generator().manual_seed(index)
            u = torch.rand(1, generator=g).item()
            # par inversion : P(n - 1 >= k) = (1-p)^k ; 1 - u car u peut valoir 0
            n = 1 + int(math.log(1 - u) / math.log(1 - self.p_geom))
            idx = torch.randperm(H * W, generator=g)[:n]
            points = torch.stack([idx // W, idx % W], dim=1).tolist()

        ab_hint, masque = make_hints(ab, points, colors=colors)   # carrés 7x7 de couleur moyenne + masque
        x = torch.cat([img_L, ab_hint, masque], dim=0)

        return x, torch.cat([img_A, img_B], dim=0)
