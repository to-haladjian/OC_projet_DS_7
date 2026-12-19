# BrainScanAI : classification semi-supervisée d'IRM cérébrales

> Projet de formation OpenClassrooms (parcours Data Scientist – Machine Learning).
> Contexte fictif : **CurelyticsIA**, start-up e-santé qui assiste les radiologues,
> veut savoir si l'on peut classer des IRM cérébrales (normal / cancer) alors que
> presque aucune image n'est annotée.

## Le problème

- 1 506 IRM cérébrales anonymisées (512 × 512), **1 410 après dédoublonnage** (hash MD5).
- Seulement **99 images annotées** par des radiologues (50 cancer, 49 normal), soit 7 % du jeu.
- 1 311 images sans label.

Faire annoter toutes les images coûterait trop cher. La question est donc : peut-on
s'appuyer sur les images non annotées pour entraîner un classifieur fiable, et à quel
coût passer à 4 millions d'images avec un budget de 5 000 € ?

## Démarche

```
IRM ──► exploration + dédoublonnage ──► ResNet gelé (ImageNet) ──► embeddings
                                                                       │
                     99 labels ──► score ARI ◄── PCA + clustering ◄────┘
                                                      │
                        pseudo-labels (1 311 images) ─┴──► ResNet-18 fine-tuné
```

1. **Exploration** : résolutions, canaux, tailles de fichiers, intensité des pixels. Les
   images de cancer sont nettement plus sombres (moyenne 46 contre 62, Mann-Whitney
   p = 0,0005).
2. **Extraction de features** : ResNet-18, 34 et 50 pré-entraînés sur ImageNet, couches
   gelées, sortie de la couche `avgpool`. Deux prétraitements comparés : avec et sans
   égalisation d'histogramme (CLAHE).
3. **Clustering** : standardisation, PCA à 80 % de variance, puis K-Means, GMM et
   DBSCAN sur les 6 jeux d'embeddings. Chaque combinaison est notée par l'ARI sur les
   99 images annotées, qui ne servent qu'à cette évaluation.
4. **Pseudo-labellisation** : la meilleure combinaison étiquette les 1 311 images sans
   label.
5. **Classification** : un ResNet-18 fine-tuné, entraîné de trois façons et évalué sur
   le même jeu de test de 20 images annotées, jamais vu à l'entraînement.

## Résultats

**Clustering (ARI sur les 99 images annotées)**

| Embeddings | K-Means | GMM | DBSCAN |
|---|---|---|---|
| ResNet-18 sans CLAHE | 0,37 | **0,48** | 0,00 |
| ResNet-18 avec CLAHE | 0,37 | 0,45 | 0,00 |
| ResNet-34 sans CLAHE | 0,30 | 0,30 | 0,00 |
| ResNet-50 sans CLAHE | 0,11 | 0,11 | 0,00 |

Le plus petit modèle donne les meilleurs regroupements, et CLAHE les dégrade : les
ResNet ont été pré-entraînés sur des images sans égalisation d'histogramme.

**Classification (jeu de test de 20 images)**

| Approche | Données d'entraînement | Accuracy | F1 | Recall |
|---|---|---|---|---|
| Supervisée | 79 images annotées | 1,00 | 1,00 | 1,00 |
| Pseudo-labels seuls | 1 311 images pseudo-labellisées | 0,85 | 0,82 | 0,85 |
| Pseudo-labels puis fine-tuning | 1 311 + 79 images | 0,95 | 0,95 | 0,95 |

Le recall et le F1 priment sur l'accuracy, car l'erreur la plus coûteuse est un cancer
non détecté.

**Passage à l'échelle** : annoter 4 millions d'images par des radiologues coûterait
environ 4 M€. Le plan proposé tient dans 5 000 € : pseudo-labels générés par le modèle,
puis annotation ciblée (active learning) des ~5 000 images les plus incertaines.

## Limites

- Le jeu de test ne compte que **20 images** : un score parfait sur si peu d'images ne
  prouve pas que le modèle supervisé est meilleur. Une validation croisée et un jeu de
  test plus grand sont nécessaires.
- Avec un ARI de 0,48, une part importante des pseudo-labels est fausse, ce qui explique
  l'écart du modèle entraîné sur les pseudo-labels seuls.
- Aucune validation par un radiologue n'a été faite sur les erreurs du modèle.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `Haladjian_Thomas-Oshagan_1_Notebook_032026.ipynb` | Exploration, extraction des embeddings, clustering, pseudo-labels |
| `Haladjian_Thomas-Oshagan_2_Notebook_032026.ipynb` | Classification : supervisé, pseudo-labels seuls, pseudo-labels puis fine-tuning |
| `Haladjian_Thomas-Oshagan_3_Presentation_032026.pptx` | Support de présentation |

Les notebooks sont enregistrés avec leurs sorties : les graphiques et résultats se
lisent directement sur GitHub.

## Reproduire

Les images ne sont pas incluses dans le dépôt. Placez-les ainsi :

```
data/
├── avec_labels/
│   ├── cancer/
│   └── normal/
└── sans_label/
```

```bash
poetry install
poetry run jupyter notebook
```

Exécutez le notebook 1, qui écrit les embeddings et les pseudo-labels dans `features/`,
puis le notebook 2. Un GPU est utilisé s'il est disponible ; sinon tout tourne sur CPU.

## Stack

Python 3.12 · PyTorch · torchvision · scikit-learn · SciPy · OpenCV · pandas ·
Matplotlib · seaborn
