import warnings
from skimage import color


def convert_to_rgb(img_lab):
    """Lab -> RGB dans [0, 1]."""
    # couleurs prédites hors gamut sRGB : lab2rgb les ramène dans [0, 1] et prévient à chaque image, on masque ce warning
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Conversion from CIE-LAB")
        return color.lab2rgb(img_lab)
