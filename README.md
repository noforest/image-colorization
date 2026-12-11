# Colorisation guidée par clics

Projet de vision par ordinateur, ENSEIRB-MATMECA, 3A IA, 2026/2027.
Louis Henkel, Noah Forest, Yoann Moresco.

L'utilisateur donne une image en niveaux de gris et clique quelques points en
indiquant leur couleur. Un U-Net colorise le reste de l'image. Le réseau
travaille dans l'espace Lab : il reçoit la luminance L, les couleurs (a, b) des
clics et un masque des clics, et il prédit les deux canaux a et b.

Le rapport (rapport.pdf) explique la méthode et les résultats. Les slides de la
soutenance sont dans slides.pdf.


## Organisation des fichiers

    README.md                  ce fichier
    rapport.pdf                rapport (8 pages + annexes)
    slides.pdf                 slides de la soutenance
    requirements.txt           dépendances Python
    clicks/0853x2.json         exemple de clics utilisateur sur l'image de test 0853x2.png
    data/model_weights/        historiques d'entraînement des modèles B et D (JSON),
                               les poids sont à télécharger (voir plus bas)
    src/
        main.py                point d'entrée: entraînement, test, affichage, interface
        model.py               U-Net, boucle d'entraînement, test d'overfit, évaluation
        unet_pieces.py         blocs du U-Net (double conv, descente, remontée)
        preprocessing.py       dataset: passage en Lab, resize, crops, clics simulés
        hints.py               clics: carrés de couleur, clics automatiques, lecture/écriture JSON
        utils.py               chemins, graine aléatoire
        pretrained_encoder.py  modèle C: U-Net avec encodeur ResNet34 pré-entraîné
        scripts/
            show_model.py      prédiction sur une image et affichage des courbes
            interactive.py     interface Jupyter : clic + choix de la couleur
            to_lab.py          conversion Lab -> RGB
            download_data.sh   téléchargement de DIV2K
            download_imagenet.sh / download_imagenet.py
                               téléchargement de 10 000 images ImageNet
    unicolor/
        unicolor_test.py       évaluation d'UniColor avec nos clics automatiques
        requirements.txt       dépendances propres à UniColor


## Installation

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Toutes les commandes se lancent depuis la racine du projet. Un GPU est
fortement conseillé pour l'entraînement. Cependant, le test et l'affichage
marchent sur CPU.


## Données

DIV2K (800 images en train, 100 en test) :

    bash src/scripts/download_data.sh

Les images arrivent dans data/colored/train et data/colored/test. Les 800
images de train sont découpées en 640 pour l'entraînement et 160 pour la
validation, toujours de la même façon (graine fixe = 42).

ImageNet (8000 images en train utilisées par les modèles B, C et D) :

    echo "HF_TOKEN=<votre token Hugging Face>" > .env
    bash src/scripts/download_imagenet.sh

Il faut un compte Hugging Face qui a accepté les conditions du dataset
ILSVRC/imagenet-1k. Les images arrivent dans data/imagenet/train.


## Poids des modèles

Les poids sont trop lourds pour l'archive (98 Mo à 498 Mo). Ils sont sur
Google Drive :

    https://drive.google.com/drive/folders/1js6SoZDxGkifEWZPuufSC2r5R_SnFu20

Il faut les mettre dans data/model_weights/. Avec gdown, en une commande :

    pip install gdown
    gdown --folder https://drive.google.com/drive/folders/1js6SoZDxGkifEWZPuufSC2r5R_SnFu20 -O data/model_weights

Correspondance avec les modèles du rapport :

    5_model_div2k_1203-1937.pt           modèle A : U-Net 4 niveaux, DIV2K seul
    6_model_div2k_imagenet_1205-1638.pt  modèle B : U-Net 4 niveaux, DIV2K + ImageNet
    pretrained_unet_rgb.pth              modèle C : encodeur ResNet34 pré-entraîné, DIV2K + ImageNet
    9_model_D_unet_5_couches.pt          modèle D : U-Net 5 niveaux, DIV2K + ImageNet
    7_model_div2k_MSE_1206-1626.pt       comme A mais avec une perte MSE (annexe du rapport)


## Utilisation

Métriques (L1, PSNR, SSIM, LPIPS) sur les 100 images de test, avec 10 clics
automatiques par image :

    python src/main.py --load-model data/model_weights/6_model_div2k_imagenet_1205-1638.pt --test

Une image avec les 10 clics automatiques (original, entrée avec les clics,
prédiction) :

    python src/main.py --load-model data/model_weights/6_model_div2k_imagenet_1205-1638.pt --image data/colored/test/0853x2.png --test

Une image avec des clics de l'utilisateur. Si clicks/<nom de l'image>.json
existe, ces clics sont repris (c'est le cas de 0853x2.png). Sinon une fenêtre
s'ouvre pour cliquer : clic gauche pour ajouter et la touche Entrée pour
terminer. Pour refaire les clics, il suffit de supprimer le JSON.

    python src/main.py --load-model data/model_weights/6_model_div2k_imagenet_1205-1638.pt --image data/colored/test/0853x2.png

Sans --load-model, main.py charge le dernier .pt de data/model_weights par
ordre alphabétique (ici le modèle D).
Le nombre de niveaux du U-Net (4 ou 5) est lu dans les poids.

Interface interactive (choix de la couleur de chaque clic, prédiction mise à
jour à chaque clic). Elle ne marche que dans Jupyter. Avec le venv activé :

    pip install jupyterlab
    jupyter lab

puis dans un notebook :

    %run src/main.py

On peut aussi lancer les cellules #%% de src/main.py dans VS Code. Les
arguments sont ceux écrits dans la branche Jupyter de main.py, à modifier pour
changer d'image ou de modèle.

Modèle C (encodeur pré-entraîné), mêmes conditions de test que les autres :

    python src/pretrained_encoder.py --eval data/model_weights/pretrained_unet_rgb.pth


## Entraînement

    python src/main.py --retrain                             modèle A
    python src/main.py --retrain --imagenet                  modèle B
    python src/main.py --retrain --imagenet --fifth_layer    modèle D
    python src/pretrained_encoder.py --retrain               modèle C

Pour les modèles A, B et D : AdamW, learning rate 3e-4, batch 16, perte L1,
early stopping avec une patience de 10 sur la perte de validation. Les poids et
l'historique (une ligne par epoch) sont écrits dans data/model_weights/. Le
modèle C est sauvé dans data/checkpoints/lab_unet_rgb.pth. Le modèle MSE
s'obtient en remplaçant nn.L1Loss par nn.MSELoss dans UNet.fit (model.py).

Test de bon fonctionnement : le réseau apprend par coeur 3 images du train,
puis les affiche. Si elles ne ressortent pas presque identiques, il y a un bug
dans la chaîne de traitement.

    python src/main.py --overfit 3


## Comparaison avec UniColor

unicolor/unicolor_test.py évalue UniColor (https://github.com/luckyhzt/unicolor)
sur nos 100 images de test, avec les positions de nos 10 clics automatiques.
Il faut cloner le dépôt UniColor, installer unicolor/requirements.txt dans un
environnement à part, télécharger leur checkpoint ImageNet (voir leur README),
puis lancer le script depuis la racine du dépôt cloné. Les chemins en haut du
script (INPUT_DIR, CHECKPOINT, SRC_DIR) sont à adapter selon l'endroit du
clone. Le script écrit les images et un fichier metrics.csv.


## Différences avec la soutenance

Le travail a continué après la soutenance. Le rapport ajoute :

- le modèle C, avec un encodeur ResNet34 pré-entraîné sur ImageNet. C'était une
  perspective dans les slides.
- le modèle D, un U-Net à 5 niveaux. Les slides le jugeaient inutile d'après le
  calcul du champ réceptif. Nous l'avons entraîné pour le vérifier.
- la comparaison avec UniColor, une méthode de l'état de l'art.
- le choix de la couleur de chaque clic dans l'interface (interactive.py), qui
  était aussi une perspective.
- une étude de la propagation d'un seul clic, avec sa vraie couleur puis avec
  une couleur imposée.

Les métriques de A et B diffèrent parfois d'une unité sur le dernier chiffre
entre les slides et le rapport. Les valeurs du rapport sont celles à retenir.
