# Détection de fissures — Travaux publics

Démo de vision par ordinateur : classification d'images de béton/chaussée
en `Positive` (fissure) ou `Negative` (pas de fissure), via transfer
learning sur MobileNetV2.

## Contenu

- `crack_detection_notebook.ipynb`: entraînement complet du modèle
- `model/` — modèle entraîné (`crack_detector_final.keras`) + `class_names.txt`
## Utilisation rapide

Prédiction avec le modèle déjà entraîné :
```python
model = tf.keras.models.load_model("model/crack_detector_final.keras")
```

## Modèle

MobileNetV2 pré-entraîné + classification (Dense 128 →
Dense 1, sigmoid).

## Limites

Classification par patch, pas de détection d'objets précise. Outil d'aide à
la priorisation, ne remplace pas une inspection humaine qualifiée.
