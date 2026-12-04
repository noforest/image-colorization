# PRESENTATION

## Plan

## Presentation du sujet

- on prends des images en gris et on doit les coloriser
- probleme surdeterminé car en RGB nb infini de choix pour attendre la valeur de gris donnée
- intro espaces de representation d'images (RGB vs LAB)

## Architecture

- UNET avec 4 niveaux
- Kernel 3x3
- Max Pool
- Talles exactes à ajouter

## Dataset
- Dif2K (800)
- ImageNet (10k)

## Crops
- Choisir les crops:
  - debut 1% colorié (resultat) 
  - puis suivant une distribution log-uniforme
  - enfin selon nombre de clic

## Extra features
- choix de endroit de clics


## Amélioration

- Interface pour utilisateur
- Encoder préentrainer pour mieux reconnaitre les contour de l'image
