# Colorisation guidée par clics (U-Net, DIV2K)

L'utilisateur clique quelques points sur une image en niveaux de gris et donne leur couleur. Le réseau colorise le reste.

## Pipeline

```
DIV2K (800 images couleur en train, 100 en validation)
- passage en Lab : L = entrée, (a, b) = cible

- carrés de 256 × 256 tirés au hasard, retournements (augmentation)

- scribbles simulés: quelques pixels tirés au hasard gardent leur vraie
  couleur (a, b) /!\ un masque vaut 1 sur ces pixels, 0 ailleurs

- U-Net : entrée 4 canaux = L + (a, b) des scribbles + masque PUIS sortie (a, b)

- perte entre (a, b) prédits et vrais, sur toute l'image

- on recolle L d'origine + (a, b) prédits → conversion en RGB

- évaluation : PSNR, SSIM, LPIPS selon le nombre de scribbles, et regarder
  les images

A l'inférence : c'est l'utilisateur qui place les points.
- clic gauche : ajouter, clic droit : annuler
- clics sauvegardés dans clicks/<image>.json (supprimer le fichier pour refaire)
- chaque clic = carré 7 × 7 de la couleur moyenne autour du point
```

Lab converti à la volée (pas précalculé) : même résultat, ~1,5 Go de PNG au
lieu de ~7 Go de Lab, une seule source de données, même code à l'entraînement
et à l'inférence.

## Pourquoi la couleur reste près du point cliqué

- À l'entraînement, le modèle voit beaucoup d'indices (6 à 655 pixels par crop
  256 × 256 -- car on choisi le nombre de hints selon une densité suivant une loi
  log-uniforme) : la vraie couleur est toujours à ~5-10 px. Il a donc appris à
  recopier l'indice le plus proche sur quelques pixels, pas à propager loin.
- Avec 10 clics sur 678 × 1020, les clics sont à ~260 px les uns des autres :
  c'est un cas jamais vu.
- Un pixel de sortie ne « voit » qu'environ 100 px autour de lui (champ
  réceptif) : loin d'un clic, il ne voit aucune couleur et prédit du gris.
- Les clics sont des carrés 7 × 7, alors qu'à l'entraînement ce sont des
  pixels isolés.

Pour y remédier : simuler de vrais clics à l'entraînement (peu de patchs de
couleur moyenne) et agrandir le champ réceptif (cf. TODO, étapes 2 et 3).

--> même après les 3 points du todo si dessous: le prb persiste.
Il faut augmenter le champ réceptif:
- réduire l'image en entrée --> RESIZE = 512.
    - en entrée on a la taille de l'image par défaut
    - caché dans le modèle en preprocessing, on resize à 512
    - on "dénormalize" en resizant et interpolant l'image pour retrouver la taille originale.
    (- on preprend le L_origin pour avoir de gris moins flou -- originale)
- mettre un 5eme niveau sert à rien car champ réceptif > à taille du crop donc on  va apprendre des pixels blank.

## TODO synthétique
1. [x] Resize(256) côté court au train et au test, crop 256 + flip (plus de rotation)
2. [x] Clics train/valid : n = 1 + géom(1/8) par crop (≈ 10 clics par image au test), plus de log-uniforme
3. [x] Option --overfit N, EPOCHS 50 -> 200 (patience 10 inchangée)
4. [x] Overfit (1er essai, BatchNorm) : appris par cœur en mode train (L1 ≈ 2 sur ±110), mais
       couleurs décalées à l'affichage en mode eval (guépard bleuté, piscine jaune) -> cf. GroupNorm ci-dessous
5. [x] BatchNorm2d -> GroupNorm(32, C) dans `unet_pieces.py`
6. [x] Relancer l'overfit (GroupNorm) : `python src/main.py --overfit 3` -> les 3 images ressortent
       quasi identiques aux originales (couleurs et contours) : le code est sain
7. [ ] Retrain : `python src/main.py --retrain`, noter la ligne dans "Historique des poids"
8. [ ] Test : `--load-model <nouveau.pt> --image data/colored/test/0850x2.png --test` (+ 2-3 autres)
       -> la couleur cliquée doit couvrir l'objet et s'arrêter à ses contours ; comparer à `3_loguniforme_plus_geometrique.pt`
9. [ ] Si contours encore mauvais : encodeur ResNet34 pré-entraîné ImageNet (conv1 à 4 canaux, pad multiple de 32)
10. [ ] Si encore terne / mauvais sur images inconnues : ajouter les images ImageNet

**Pourquoi ça bloquait.** À l'entraînement, on donnait au réseau des crops 256×256 tirés dans une image
réduite à 512×770 (1/6 de l'image), avec 4 à 50 clics par crop ; au test, l'utilisateur met 10 clics sur
l'image entière, soit ~1,7 clic sur une surface de crop. Le réseau n'a jamais vu des clics aussi espacés :
il recopie la couleur autour de chaque clic, et loin des clics, hors de son champ réceptif (~100 px utiles),
il met une couleur moyenne terne.

**Ce qui change.** On réduit les images à 256 de côté court (256×384) : le crop 256×256 garde l'image
presque entière (2/3 de la largeur), donc « n clics par crop » ≈ « n clics par image », et 1 + géom(1/8)
(~8 en moyenne) correspond aux 10 clics du test. Le champ réceptif couvre aussi une plus grande part de
l'image, donc un clic peut colorer tout un objet. Autres changements : plus de tirage log-uniforme,
plus de rotation (flip seulement), 200 epochs max au lieu de 50, option `--overfit`.

**Pourquoi la GroupNorm.**

*Le problème de la BatchNorm.* Le réseau a deux modes : `train` pendant l'apprentissage, `eval` pour
prédire (`show_image`, `test()`). En `train`, la BatchNorm normalise avec les stats (moyenne, variance)
des images en cours. En `eval`, elle utilise à la place une moyenne de ces stats, mémorisée pendant
tout l'entraînement. Pour l'overfit, cette moyenne mélange piscine bleue, guépards orange et forêt
verte : elle ne correspond à aucune des 3 images, donc toutes les couleurs sont décalées. En mode
`train`, le même modèle reproduit pourtant les 3 images presque parfaitement.

*Pourquoi on ne l'avait pas vu avant.* Au retrain, les batchs contiennent 16 crops variés : la moyenne
mémorisée ressemble à une image « moyenne », le décalage est modéré (il ternit sans inverser les
couleurs). L'overfit est le pire cas : batch de 1 et 3 images très différentes, donc le défaut saute
aux yeux.

*La solution.* La GroupNorm calcule toujours ses stats sur l'image en cours, en `train` comme en `eval`
et quelle que soit la taille du batch : plus de moyenne mémorisée, donc plus de décalage.

*`GroupNorm(32, C)`.* `C` = nombre de canaux de la couche (64, 128… 1024), comme dans `BatchNorm2d(C)`.
`32` = nombre de groupes : les C canaux sont découpés en 32 paquets, chacun normalisé séparément
(valeur standard de Wu et He 2018, et tous les C sont divisibles par 32).

**Pourquoi l'overfit et le retrain.** L'overfit vérifie que le code peut reproduire une image quand la tâche
est la plus facile possible : si ça échoue, c'est un bug, inutile de réentraîner. Le retrain (7) teste
ensuite la vraie correction : le même nombre de clics au train et au test.

Les anciens poids (BatchNorm, entraînés à 512) **ne se chargent plus** dans le modèle GroupNorm :
il faut réentraîner. `model_overfit_*.pt` n'est jamais pris comme modèle par défaut.



---
# Anciens todos -- sert d'historique


## TODO (dans l'ordre)

1. [x] **Métriques** PSNR / SSIM / LPIPS selon le nombre de clics : pour
   comparer chaque changement qui suit
2. [x] **Simuler des clics à l'entraînement** au lieu d'une densité de pixels :
   nombre de clics géométrique (p=1/8, 0 inclus), patchs de 1×1 à 9×9 de couleur
   moyenne (Zhang 2017). Aujourd'hui le modèle voit 6 à 655 pixels isolés par
   crop, alors que 10 clics sur 678×1020 ≈ 1 patch 7×7 par crop : jamais vu, d'où
   la couleur qui reste autour du point
3. [x] **Agrandir le champ réceptif** (~100 px aujourd'hui) : 4ᵉ niveau /
   maxpool en plus (en cours, donne de meilleurs résultats), sinon convs dilatées
   ou branche globale dans le bottleneck\


## TODO clément
1. [ ] test sur train (but: faire overfitter pour voir si ça marche)
2. [x] varier le nombre de points en train (loi géométrique)
3. [ ] tester sur un dataset plus grand (ImageNet ? -- 10k images)
4. [ ] tester d'autres loss
5. [ ] voir si ça marche mieux si on normalise pas les canaux ab
6. [ ] tout mettre à 256 mais on le fait deja sous le capot

### Le modèle ignore les clics (`model20261202-1126.pt`)
Constat : sur des images du train, la sortie est presque la même avec ou sans clics.
Même à l'endroit d'un clic vert (herbe de 0023), il met du brun. Les couleurs sont
2× moins saturées que la vérité (effet sépia).

Pourquoi : à l'entraînement, 25 % des crops n'ont aucun clic, et la plupart en ont
1 ou 2 (un patch 7×7 = 0,07 % du crop). L'erreur se fait donc presque partout loin
de tout clic : le réseau a appris à coloriser seul, sans regarder les clics. Comme
il hésite sur les couleurs, la L1 le pousse vers une couleur moyenne, terne.
La v1 avait toujours entre 6 et 655 pixels de couleur par crop : la solution la plus
simple pour elle était de les recopier en suivant les contours, d'où des bords nets.

Pourquoi le resize n'a rien changé : il sert à propager un clic plus loin (le
champ réceptif couvre plus d'image). Mais le réseau ne se sert pas des clics, donc il
n'y a rien à propager. En plus, 678 → 512 ne réduit l'image que de 25 % : le gain
de champ réceptif est faible.

« Image du train » ≠ overfit : le réseau n'a vu que des crops 256 aléatoires avec
d'autres clics, jamais l'image entière, et l'entraînement s'est arrêté à l'epoch 14.

7. [x] Clics à l'entraînement, tirés par crop : 50 % dense (n log-uniforme dans [5, 50[),
   50 % `n = 1 + géom(1/4)` (jamais 0), carrés 7×7. Valid : toujours `1 + géom`.
   [ ] puis fine-tune avec peu de clics si besoin → l'obliger d'abord à utiliser les clics
7. [ ] faire une version full log uniforme PUIS full `n = (1 +) geometrique(1/4)`
8. [ ] Patience ~10 + `ReduceLROnPlateau` (ou early stopping sur LPIPS) → la val L1
   s'améliore en rendant l'image plus terne, donc elle arrête l'entraînement trop tôt
9. [ ] Vrai test d'overfit (cf. 1.) : 1 à 5 images entières, sans augmentation, clics fixes,
   sans early stopping → s'il ne les reproduit pas, c'est un bug et non l'entraînement
10. [ ] Vérifier : la sortie doit changer nettement avec les clics, et la couleur
    cliquée doit être recopiée à l'endroit du clic
11. [ ] Ensuite seulement, réévaluer le resize (une fois que les clics sont utilisés)

- **lire plus_de_details.md**



**Tout ce qui est en dessous est optionnel je pense :**
4. [ ] *(seulement si besoin)* Remplacer BatchNorm par GroupNorm : utile
   uniquement si le nombre de clics au test sort de la plage vue à
   l'entraînement (après l'étape 2 ce ne devrait plus être le cas)
5. [ ] *(optionnel)* Augmentation d'échelle : redimensionner aléatoirement
   (côté court entre 256 et la taille d'origine) avant le crop 256, pour être
   robuste à la taille des objets. Pas d'entraînement sur images seulement
   réduites : on infère en pleine résolution, les objets n'auraient pas la
   même taille
6. [ ] L1 pondérée par la saturation de la vérité terrain : la L1 seule tend
   vers la médiane ≈ gris quand le modèle hésite
7. [ ] Encodeur pré-entraîné ImageNet (resnet34, conv1 à 4 canaux, pad multiple
   de 32) : le U-Net from scratch sur 640 images ne sait pas ce qu'est un objet
   (couleurs à cheval sur deux objets)
8. [ ] Si encore terne : classification sur ab quantifié + rééquilibrage +
   annealed mean (Zhang 2016)
9. [ ] En dernier recours : perte adversariale type ChromaGAN (cf. `refs/`)
10. [ ] Régler les hyperparamètres en validation
11. [ ] Rangement : `normalize` / `denormalize` dans `MyDataset`, re-ranger les fichiers

## Historique des poids

| Poids | Commit | Indices à l'entraînement | Meilleure epoch | Val loss |
|---|---|---|---|---|
| `1_model20261117-1613.pt` | `50b473b` | masque 1 %, `n_aug=0` | 12/15 | 0.0524 |
| `model20261117-2301.pt` | `1697c79` | densité log-uniforme 0,01 %-1 %, `n_aug=1` | 9/12 | 0.0889 |
| `model20261125-1607.pt` | `e6dc0ba` | clics simulés : nombre ~ géométrique(p=1/4, 0 inclus), carrés 7×7 de couleur moyenne, `n_aug=1` | 26/29 | 0.0811 |
| `5_model_div2k_1203-1937.pt` (= `model20261203-1937.pt`) | `0f273da` | clics `n = 1 + géom(1/8)` (jamais 0), carrés 7×7, `n_aug=1` | 52/62 (de mémoire) | 0.0616 (recalculée) |
| `6_model_div2k_imagenet_1205-1638.pt` | `f220616` | comme `5_`, train DIV2K + 8000 images ImageNet | 75/85 | 0.0524 |

Communs : AdamW lr 3e-4, patience 3, L1, crop 256, split seed 42.
Batch 32 pour `1613` et `2301`, batch 16 pour `1607`.
Les val loss ne sont pas comparables entre elles (indices simulés différents).

- `1607` : **UNet à 4 niveaux (4 MaxPool)** au lieu de 3, soit un champ
  réceptif plus grand (~200 px au lieu de ~100) ; 124 Mo au lieu de 31 Mo.
  En test, les images doivent être paddées à un multiple de 16 (2⁴) au lieu
  de 8 : `PadToMultiple(16)`. Ces poids ne se chargent pas dans l'ancien UNet
  à 3 niveaux, et inversement.
  Valid à la meilleure epoch (≈ 26-29) : PSNR ≈ 21,3 dB, SSIM ≈ 0,92,
  LPIPS ≈ 0,18 (métriques en RGB, sur les crops 256 de validation).

- `5_model_div2k_1203-1937.pt` : copie à l'octet près de `model20261203-1937.pt`.
  C'est le retrain (étape 7 du TODO) après le passage à la GroupNorm.
  Lancé avec `python src/main.py --retrain` sur le code du commit `0f273da`
  (seul le README change ensuite dans `296b8d7`), DIV2K seul (640 train / 160 valid).
  - Modèle : UNet à 4 niveaux (64 → 1024), **GroupNorm(32, C)**, sortie Tanh, entrée 4 canaux (L, ab des clics, masque).
  - Entraînement : AdamW lr 3e-4, batch 16, L1, `EPOCHS = 200` au maximum, **patience 10** sur la val loss
    (on garde le meilleur état), pas de scheduler, `num_workers=4`.
  - Préprocessing : Lab normalisé (L : (L−50)/50, ab : /110), **Resize(256) sur le côté court**.
    En train : RandomCrop 256, plus une copie avec flip horizontal (`n_aug=1`, pas de rotation).
    En valid : CenterCrop 256.
  - Clics en train : `n = 1 + géom(p=1/8)` (≈ 8 en moyenne), placés uniformément dans le crop,
    carrés 7×7 de couleur moyenne. En valid : mêmes clics, graine fixe par index.
  - Meilleure epoch 52 (de mémoire, pas de log), donc arrêt à l'epoch 62 avec la patience 10.
    L'historique n'a pas été sauvé (le JSON n'est écrit que depuis `9ed303a`).
  - Valid recalculée le 05/12 avec ces poids (déterministe) : L1 0.0616, PSNR 23,40 dB,
    SSIM 0,922, LPIPS 0,159.
  - Écarts avec le code actuel (`9ed303a`) : l'option `--imagenet` (désactivée par défaut),
    l'historique sauvé en `model<date>_history.json` à chaque epoch, et un import torchmetrics.
    Les hyperparamètres et le préprocessing n'ont pas changé : `python src/main.py --retrain`
    refait le même entraînement. Les poids ne seront pas identiques au bit près, car la graine 42 est fixée
    mais pas le mode déterministe cuDNN. Les résultats devraient être très proches.

- `6_model_div2k_imagenet_1205-1638.pt` : même entraînement que `5_`, avec ImageNet en plus dans le train.
  Lancé avec `python src/main.py --retrain --imagenet` sur le code du commit `f220616`
  (le code d'entraînement n'a pas changé depuis `9ed303a`).

- `1613` paraît meilleur car testé dans ses conditions d'entraînement (1 % =
  ~6900 points sur 678×1020, irréaliste pour un utilisateur) ; à 0,01 % il
  sort une image grise.
- `2301` est plus honnête mais terne à faible densité, et étale trop les
  couleurs à 1 % (bord de sa plage, aggravé par la BatchNorm).

## Dataset

### DIV2K (800 images)

```
./src/scripts/download_data.sh
```

- [DIV2K train LR x2](http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_LR_bicubic_X2.zip)
- [DIV2K valid LR x2](http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_LR_bicubic_X2.zip)

### Sous ensemble de Imagenet (10 000 images)

```
./src/scripts/download_imagenet.sh
```

---
# Anciens todos -- sert d'historique

- [x] transformer les images en couleurs en niveau de gris (gratuit) --> pour données d'entrainement --> utiliser div2k
- [x] pour le scribbles: laisser 1% de couleur dans les images grises pour prédire le reste. (couleurs réelles) (pour entrainement)
- [ ] à l'inférence c'est l'utilisateur qui donne les couleurs
- [ ] metrics psnr, signature noise metric

- [x] show_image
- [x] refaire proprement les bons noms (train / valid) puis test
- [ ] re ranger proprement les fichiers
- [x] entrainement avec bcp plus d'EPOCHS et early stopping (20) car sinon 800 * 0.8 = 640 images en training (640 / 32 batchs = 20 pas par epochs) si on fait que 5 epochs c'est que 100 pas
- [x] Dans base.transforms ==> mettre transforms.RandomCrop(256) ==> patch de 256 de l'image 
      (chaque pas voit des patchs différents (donc bcp + de données) + image pas écrasée + détails conservés)
- [x] MSELoss donne des couleurs saturées, utiliser nn.L1Loss ou nn.SmoothL1Loss
- [x] Ajout batchNorm2d pour accélérer la convergence du UNet
- [x] densité de hints variable à l'entraînement (sinon modèle voit que du 1% et sera perdu)
- [ ] créer une fonction normalize et déplacer la fonction denormalize dans MyDataset
- [x] Mettre des num_workers dans les DataLoaders
- [x] factoriser show_image avec MyDataset
- [x] Dans MyDataset, un paramètre de mode :
    - [x] train: RandomCrop + augmentations + Normalize + hints aléatoires (densité variable)
    - [x] valid : CenterCrop 256 (ou image entière), pas d'augmentation, Normalize + hints aléatoires
    - [x] test : image entière + pad pour être un multiple de 8, pas d'augmentation, Normalize + hints tirés avec une graine fixe (pour PSNR / SSIM reproductibles)
    (multiple de 8 car on fait 3 maxpool -- on a divisé l'image par 2, 3 fois donc 2^3=8)
- [ ] faire de la cross validation ?
- [ ] régler hyperparamètres en validation
- [ ] inférer en basse résolution (réduire ×2-4, prédire ab, remonter ab en bilinéaire, recoller le L d'origine) : le champ réceptif (~96 px) couvre alors plus de scène, teste l'hypothèse sans réentraîner
- [ ] simuler des clics au lieu d'une densité (nombre géométrique p=1/8, 0 inclus) : 10 clics sur 678×1020 ≈ 1 hint par crop 256², jamais vu à l'entraînement (min ≈ 6,5)
- [ ] hints en petits patchs 1×1 à 9×9 de couleur moyenne (Zhang 2017) : un pixel isolé est noyé dès la 1ʳᵉ conv, un clic utilisateur est une zone
- [ ] `show_image(..., n_clicks=10)` au lieu de `p` : un nombre de clics a le même sens quelle que soit la taille de l'image
- [ ] entraîner sur images réduites (côté court aléatoire 256-400 puis crop 256) : le crop voit presque toute la scène, cohérent avec l'inférence basse résolution
- [ ] agrandir le champ réceptif (4ᵉ niveau UNet, convs dilatées ou branche globale dans le bottleneck) : un clic ne peut pas colorer un train de ~800 px avec un champ réceptif de ~96 px
- [ ] encoder pré-entraîné ImageNet (resnet34 torchvision, conv1 passée à 4 canaux, pad multiple de 32) : le UNet from scratch sur 640 images n'apprend pas ce qu'est un objet, d'où des couleurs à cheval sur deux objets (chapeau bleu/beige)
- [ ] remplacer BatchNorm par GroupNorm : les stats figées en eval ne s'adaptent pas au nombre de hints de test
- [ ] L1 pondérée par la saturation de la vérité terrain : la L1 seule tend vers la médiane ≈ gris quand le modèle hésite, d'où les couleurs ternes
- [ ] si encore terne, classification sur ab quantifié + rééquilibrage + annealed mean (Zhang 2016) : force le modèle à choisir une couleur au lieu de moyenner
- [ ] en dernier recours, perte adversariale type ChromaGAN (cf. `refs/`) : couleurs plus réalistes mais entraînement plus lourd





## TODO (dans l'ordre)

1. [x] **Métriques** PSNR / SSIM / LPIPS selon le nombre de clics : pour
   comparer chaque changement qui suit
2. [x] **Simuler des clics à l'entraînement** au lieu d'une densité de pixels :
   nombre de clics géométrique (p=1/8, 0 inclus), patchs de 1×1 à 9×9 de couleur
   moyenne (Zhang 2017). Aujourd'hui le modèle voit 6 à 655 pixels isolés par
   crop, alors que 10 clics sur 678×1020 ≈ 1 patch 7×7 par crop : jamais vu, d'où
   la couleur qui reste autour du point
3. [x] **Agrandir le champ réceptif** (~100 px aujourd'hui) : 4ᵉ niveau /
   maxpool en plus (en cours, donne de meilleurs résultats), sinon convs dilatées
   ou branche globale dans le bottleneck\


## TODO clément
1. [ ] test sur train (but: faire overfitter pour voir si ça marche)
2. [x] varier le nombre de points en train (loi géométrique)
3. [ ] tester sur un dataset plus grand (ImageNet ? -- 10k images)
4. [ ] tester d'autres loss
5. [ ] voir si ça marche mieux si on normalise pas les canaux ab
6. [ ] tout mettre à 256 mais on le fait deja sous le capot

### Le modèle ignore les clics (`model20261202-1126.pt`)
Constat : sur des images du train, la sortie est presque la même avec ou sans clics.
Même à l'endroit d'un clic vert (herbe de 0023), il met du brun. Les couleurs sont
2× moins saturées que la vérité (effet sépia).

Pourquoi : à l'entraînement, 25 % des crops n'ont aucun clic, et la plupart en ont
1 ou 2 (un patch 7×7 = 0,07 % du crop). L'erreur se fait donc presque partout loin
de tout clic : le réseau a appris à coloriser seul, sans regarder les clics. Comme
il hésite sur les couleurs, la L1 le pousse vers une couleur moyenne, terne.
La v1 avait toujours entre 6 et 655 pixels de couleur par crop : la solution la plus
simple pour elle était de les recopier en suivant les contours, d'où des bords nets.

Pourquoi le resize n'a rien changé : il sert à propager un clic plus loin (le
champ réceptif couvre plus d'image). Mais le réseau ne se sert pas des clics, donc il
n'y a rien à propager. En plus, 678 → 512 ne réduit l'image que de 25 % : le gain
de champ réceptif est faible.

« Image du train » ≠ overfit : le réseau n'a vu que des crops 256 aléatoires avec
d'autres clics, jamais l'image entière, et l'entraînement s'est arrêté à l'epoch 14.

7. [x] Clics à l'entraînement, tirés par crop : 50 % dense (n log-uniforme dans [5, 50[),
   50 % `n = 1 + géom(1/4)` (jamais 0), carrés 7×7. Valid : toujours `1 + géom`.
   [ ] puis fine-tune avec peu de clics si besoin → l'obliger d'abord à utiliser les clics
7. [ ] faire une version full log uniforme PUIS full `n = (1 +) geometrique(1/4)`
8. [ ] Patience ~10 + `ReduceLROnPlateau` (ou early stopping sur LPIPS) → la val L1
   s'améliore en rendant l'image plus terne, donc elle arrête l'entraînement trop tôt
9. [ ] Vrai test d'overfit (cf. 1.) : 1 à 5 images entières, sans augmentation, clics fixes,
   sans early stopping → s'il ne les reproduit pas, c'est un bug et non l'entraînement
10. [ ] Vérifier : la sortie doit changer nettement avec les clics, et la couleur
    cliquée doit être recopiée à l'endroit du clic
11. [ ] Ensuite seulement, réévaluer le resize (une fois que les clics sont utilisés)


==> **Résultat** (`3_loguniforme_plus_geometrique.pt`) : pas beaucoup mieux. Les couleurs
restent ternes loin des clics, et la couleur ne s'arrête pas aux contours des objets (coupure
nette au milieu du train bleu de 0850). Cause : le nombre de clics n'a pas le même sens au train
et au test. Au train, il y avait 4 à 50 clics par crop, et un crop ne couvrait qu'1/6 de l'image
réduite à 512. Au test, 10 clics sur l'image entière font ~1,7 clic par surface de crop, et ces
clics sont trop espacés pour le champ réceptif. Ça a mené au **TODO synthétique** (en haut) :
resize 256, clics `1 + géom(1/8)`, test d'overfit.
- **lire plus_de_details.md**



**Tout ce qui est en dessous est optionnel je pense :**
4. [ ] *(seulement si besoin)* Remplacer BatchNorm par GroupNorm : utile
   uniquement si le nombre de clics au test sort de la plage vue à
   l'entraînement (après l'étape 2 ce ne devrait plus être le cas)
5. [ ] *(optionnel)* Augmentation d'échelle : redimensionner aléatoirement
   (côté court entre 256 et la taille d'origine) avant le crop 256, pour être
   robuste à la taille des objets. Pas d'entraînement sur images seulement
   réduites : on infère en pleine résolution, les objets n'auraient pas la
   même taille
6. [ ] L1 pondérée par la saturation de la vérité terrain : la L1 seule tend
   vers la médiane ≈ gris quand le modèle hésite
7. [ ] Encodeur pré-entraîné ImageNet (resnet34, conv1 à 4 canaux, pad multiple
   de 32) : le U-Net from scratch sur 640 images ne sait pas ce qu'est un objet
   (couleurs à cheval sur deux objets)
8. [ ] Si encore terne : classification sur ab quantifié + rééquilibrage +
   annealed mean (Zhang 2016)
9. [ ] En dernier recours : perte adversariale type ChromaGAN (cf. `refs/`)
10. [ ] Régler les hyperparamètres en validation
11. [ ] Rangement : `normalize` / `denormalize` dans `MyDataset`, re-ranger les fichiers
