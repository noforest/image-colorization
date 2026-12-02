tu me conseilles de resize plus violement ?
  donc le main problème c'est juste le nombre de clics à l'entrainement qui est trop faible ?
  il faut en mettre combien ?

Faut-il resize plus fort ?

Pas tout de suite. Tant que le réseau ignore les clics, réduire l'image ne changera rien. Une fois les clics utilisés, oui, passer à 256 (ton point 6) est une bonne idée :
- Entraînement et test se ressemblent : à 256, un crop d'entraînement couvre presque toute l'image, comme au test.
- Les clics portent plus loin : le champ réceptif couvre alors une grande partie de la scène.
- Peu de perte de qualité : la couleur (ab) varie lentement dans une image, et tu recolles déjà le L en pleine résolution.

Zhang et al. travaillent d'ailleurs à 256.

Le problème principal, c'est juste le nombre de clics ?

C'est le principal, mais pas le seul. Honnêtement, en moyenne, ton nombre de clics n'est pas aberrant :
- au test, 10 clics sur l'image réduite à 512 font environ 1 à 2 clics par crop de 256 ;
- à l'entraînement, tu en as 3 par crop en moyenne.

Le vrai problème, c'est qu'avec si peu de clics, le gain à les utiliser est trop faible pour que le réseau l'apprenne. Il trouve plus facile de coloriser seul, en terne. Deux choses aggravent ça :
- un entraînement trop court : arrêt à l'epoch 14, avec une patience de 3 ;
- la L1, qui récompense les couleurs ternes quand le réseau hésite.

La solution est de lui apprendre d'abord à recopier les clics avec beaucoup d'indices, puis de réduire progressivement.

Combien de clics ?

Par crop de 256 :

┌─────────────────────────┬─────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────────┐
│          Phase          │              Clics (patch 7×7)              │                                 But                                 │
├─────────────────────────┼─────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────┤
│ 1. Premières ~20 epochs │ log-uniforme entre 5 et 50, jamais 0        │ apprendre à recopier les clics en suivant les contours, comme ta v1 │
├─────────────────────────┼─────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────┤
│ 2. Ensuite (fine-tune)  │ n = 1 + géom(p=1/4) : 1 à ~10, 4 en moyenne │ s'adapter au cas réel, avec peu de clics                            │
├─────────────────────────┼─────────────────────────────────────────────┼─────────────────────────────────────────────────────────────────────┤
│ (option)                │ ~10 % des crops avec 0 clic                 │ garder une colorisation correcte loin des clics                     │
└─────────────────────────┴─────────────────────────────────────────────┴─────────────────────────────────────────────────────────────────────┘

Plus simple, sans phases : pour chaque crop, tire une fois sur deux un nombre « dense » (5 à 50) et une fois sur deux un nombre « réaliste » (1 + géom(1/4)). Le réseau voit les deux régimes en même temps.

Pour savoir si ça marche, regarde l'image prédite. Sous chaque clic, la couleur cliquée doit apparaître, et elle doit s'arrêter aux contours de l'objet.

Je peux coder la version « une fois sur deux » dans preprocessing.py si tu veux.
