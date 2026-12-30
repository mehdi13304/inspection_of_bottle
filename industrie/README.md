# Détection de Produits & Segmentation de Défauts sur Image — YOLO From Scratch (MVTec AD `bottle`)

Pipeline complet basé sur **YOLO entraîné exclusivement from scratch (`pretrained=False`)** sur le dataset **MVTec AD (`bottle/`)**, combinant :
1. **Détection de produits (Stage 1)** : `YOLO11-Detect` (`yolo11n.yaml`, `pretrained=False`) ou fallback OpenCV.
2. **Détection & Localisation de la partie du défaut (Stage 2)** : `YOLO11-Seg` (`yolo11n-seg.yaml`, `pretrained=False`) sur chaque ROI de bouteille détectée (ou directement sur l'image avec `--direct`), produisant le verdict **`OK` vs `DEFECT`**, la classe (`broken_large`, `broken_small`, `contamination`) et le **masque pixel exact** du défaut.

---

## Pourquoi cette architecture face à MVTec AD ?

Dans MVTec AD (`bottle/`) :
- `train/good/` ne contient **que 209 images saines** (aucun défaut).
- `test/` contient 20 images `good` et **63 images défectueuses** (`20 broken_large`, `22 broken_small`, `21 contamination`) avec leurs masques pixel dans `ground_truth/`.

Contrairement à **PatchCore** (non supervisé), YOLO est **supervisé** et entraîné ici **sans poids pré-entraînés**. Pour éviter le surapprentissage et toute fuite de données (*data leakage*), [prepare_dataset.py](src/prepare_dataset.py) :
1. Effectue un **split stratifié** strict (`train` / `val` / `test`) des images réelles.
2. Génère des **défauts synthétiques** (Copy-Paste avec fusion douce à l'intérieur du masque bouteille + augmentations symétriques sur images saines) **uniquement à partir du split `train`**.
3. Laisse `val` (37 images réelles) et `test` (36 images réelles : 20 saines + 16 défectueuses) **100% réels et intacts** pour une comparaison équitable avec PatchCore.

---

## Structure du projet

- [src/config.py](src/config.py) : chemins, classes, ratios de split et hyperparamètres.
- [src/utils.py](src/utils.py) : extraction masque bouteille, conversion masque → polygones YOLO-Seg, découpe ROI.
- [src/prepare_dataset.py](src/prepare_dataset.py) : génération de `datasets/defect_seg/` et `datasets/product_det/`.
- [src/train.py](src/train.py) : entraînement *from scratch* (`pretrained=False`) Stage 1 et Stage 2.
- [src/evaluate.py](src/evaluate.py) : métriques image-level (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`), pixel-level (`IoU`, `Dice`) et YOLO `mAP`.
- [src/image_pipeline.py](src/image_pipeline.py) : inférence sur une image ou un dossier d'images (Stage 1 + Stage 2 ou `--direct`), overlay masque défaut et rapport JSON.
- [notebooks/yolo_mvtec_bottle_colab.ipynb](notebooks/yolo_mvtec_bottle_colab.ipynb) : notebook prêt pour Google Colab GPU.

---

## Exécution rapide

### 1. Installer les dépendances (en local ou sur Colab)
```bash
pip install -r requirements.txt
```

### 2. Préparer les datasets YOLO
```bash
python src/prepare_dataset.py
```

### 3. Entraîner les modèles YOLO from scratch (`pretrained=False`)
```bash
python src/train.py --stage all --family yolo11 --scale n --product-epochs 100 --defect-epochs 180
```

### 4. Évaluer sur le split test réel (comparaison avec PatchCore)
```bash
python src/evaluate.py --weights runs/defect_seg/weights/best.pt
```

### 5. Tester sur une image ou un dossier d'images
```bash
python src/image_pipeline.py --source datasets/defect_seg/images/test --output outputs/image_predictions --report outputs/image_report.json
```
*(Option sans Stage 1 YOLO : `--direct` pour une image centrée MVTec, ou `--opencv-fallback`.)*
