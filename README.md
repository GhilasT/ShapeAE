# Auto-encodeur de Formes par Cartes de Distance RGB

Système de quantification de formes 2D via un auto-encodeur entraîné sur le dataset Google Quick Draw avec cartes de distance multi-canaux.

## Caractéristiques

- **3 canaux de distance** : Thiel (3-4), Squelette morphologique, Distance euclidienne normalisée
- **Architecture CNN** : Encodeur-Décodeur avec espace latent de dimension 128
- **Auto-supervision** : Entraînement sans labels avec BCE loss + régularisation latente
- **Invariances** : Rotations et translations aléatoires durant l'entraînement

## Installation

```bash
pip install -r requirements.txt
```

## Préparation des données

1. Télécharger les fichiers .npy du dataset Quick Draw pour les classes :
   - bed, baseball bat, banana, apple, axe, airplane, alarm_clock, eiffel_tower, bicycle, book, bread

2. Placer les fichiers dans un répertoire (ex: `data/quickdraw/`)

## Entraînement

```python
from train import train_model

model, history = train_model(
    data_dir="data/quickdraw",
    output_dir="outputs",
    epochs=50,
    batch_size=64,
    learning_rate=1e-3,
    latent_dim=128
)
```

## Visualisation

```python
from visualize import main

# Génère toutes les visualisations
main()
```

Cela créera :
- `outputs/visualizations/reconstructions.png` : Reconstructions des formes
- `outputs/visualizations/latent_space.png` : Projection t-SNE de l'espace latent
- `outputs/visualizations/training_history.png` : Courbes d'entraînement

## Utilisation du modèle

```python
import torch
from model import DistanceShapeAE
from dataset import QuickDrawDistanceDataset

# Charger le modèle
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load('outputs/best_model.pth', map_location=device)

model = DistanceShapeAE(latent_dim=128).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Encoder une image
with torch.no_grad():
    latent_code = model.encode(rgb_distance_image)
```

## Structure du projet

