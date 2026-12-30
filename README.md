# bottle-inspection : détection de défauts sur bouteilles

Application d'inspection visuelle : l'utilisateur dépose la photo d'une bouteille (même type de prise de vue que la catégorie `bottle` du jeu MVTec AD) et obtient en retour :

- le **statut** (`not_defective` / `defective`) et un **score d'anomalie** normalisé entre `0` et `1` ;
- le **type de défaut** (`broken_large`, `broken_small`, `contamination` ou `good`) ;
- le **masque du défaut** et sa **superposition** sur l'image.

Projet réalisé en trinôme. Il reprend la démarche du projet fil rouge `sentiment-app` (cadrage, environnement, dépôt Git, tests), appliquée à un cas de vision par ordinateur.

## État d'avancement

| Étape | Contenu | Statut |
| --- | --- | --- |
| TP1 | Environnement Python 3.11, structure du dépôt, fiches de cadrage, dépôt GitHub | terminé |
| Suite | Modèles de détection (PatchCore + classifieur, YOLO), API FastAPI (`api/`), interface Streamlit (`ui/`) | implémenté |

## Architecture

```text
photo de bouteille --> interface Streamlit (ui/app.py) --> API FastAPI (api/main.py) --> backend (PatchCore ou YOLO)
                                                                                              |
        statut + score [0, 1] + type + masque superposé  <------------------------------------+
```

L'interface ne charge jamais le modèle : elle passe par l'API, qui est le seul point d'accès aux modèles.

### Backends de détection (`api/predictor.py`)

- **PatchCore (`patchcore`, défaut)** : extraction de patches ResNet50 (`src/patchcore_backend.py`), calcul de distance à la banque mémoire (`models/patchcore_bottle/`), normalisation sigmoïde du score d'anomalie dans `[0, 1]` centrée sur `image_threshold`, puis classification du type de défaut (`cnn/defect_classifier.py`, avec repli sur `cnn/predict.py`).
- **YOLO (`yolo`)** : détection/segmentation via `src/yolo_backend.py` (poids sous `industrie/runs/`), retournant également un `anomaly_score` dans `[0, 1]`.

### Interface Streamlit (Membre C : AMMAL MEHDI)

L'interface Streamlit (`ui/app.py`) assure l'interaction avec l'utilisateur et la communication avec l'API FastAPI :

1. Affichage du titre du projet, sélection du backend (`patchcore` ou `yolo`) et état de connexion à l'API (`/health`).
2. Importation d'une image de bouteille.
3. Vérification si l'image a déjà été analysée pour le backend sélectionné afin d'éviter les doublons.
4. Envoi de l'image originale à l'API (`/predict`) pour analyse.
5. Récupération et affichage des résultats :
   - État de la bouteille : normale ou défectueuse.
   - Score d'anomalie (entre `0` et `1`).
   - Type de défaut.
   - Image avec overlay et masque du défaut côte à côte.

**Architecture de communication :**

```text
Utilisateur
    |
    v
Interface Streamlit (ui/app.py)
    |
    | Image originale
    v
API FastAPI (api/main.py)
    |
    | Prétraitement de l'image
    v
Modèle IA (PatchCore / YOLO)
    |
    | Prédiction et masque
    v
API FastAPI (api/predictor.py)
    |
    | Résultats JSON (status, anomaly_score in [0, 1], defect_type, mask, image)
    v
Interface Streamlit
    |
    v
Affichage des résultats
```

## Démarrage rapide

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_setup.py    # diagnostic : versions, dossiers, Git, fiches
python -m pytest -q
```

Lancer l'API et l'interface en local :

```powershell
uvicorn api.main:app --reload
streamlit run ui/app.py
```

## Structure

```text
bottle_inspection/
├── README.md
├── requirements.txt      # dépendances du projet
├── requirements.lock
├── .gitignore, .env.example
├── .github/              # intégration continue
├── api/                  # API FastAPI (main.py, predictor.py, schemas.py, image_utils.py)
├── src/                  # backends PatchCore & YOLO, prétraitement, visualisation
├── cnn/                  # classifieur de types de défauts et modèle CNN
├── industrie/            # scripts et poids d'entraînement YOLO
├── ui/                   # interface Streamlit (app.py)
├── data/                 # images (jamais dans Git)
├── models/               # modèles entraînés (patchcore_bottle/)
├── tests/                # suite de tests pytest
├── scripts/              # setup, diagnostic, création de fiche
└── docs/cadrage/         # fiches de cadrage
```

## Choix techniques retenus

- **Score d'anomalie** : normalisé entre `0` et `1` dans `api/predictor.py` (sigmoïde centrée sur `image_threshold` pour PatchCore ; confiance maximale dans `[0, 1]` pour YOLO).
- **Type de défaut** : classification supervisée sur les caractéristiques extraites (`cnn/defect_classifier.py`, ou repli CNN `cnn/predict.py`) pour PatchCore, et classe directe pour YOLO.

## Membres du trinôme

| Rôle | Nom | Identifiant GitHub | Travail de la semaine 1 |
| --- | --- | --- | --- |
| Membre A | [ASWAB MOHAMED AMINE] | [@MedAmineAswab] | |
| Membre B | [MOUSSAOUI REDA] | [@MOUSSOAUIREDA] | |
| Membre C | [AMMAL MEHDI] | [@mehdi13304] | |
