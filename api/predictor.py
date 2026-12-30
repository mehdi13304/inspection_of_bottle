
import math
import os
from pathlib import Path

import torch

from api.image_utils import encode_image
from cnn.defect_classifier import (
    DEFAULT_CLASSIFIER_PATH,
    load_defect_classifier,
    predict_defect_type,
)
from cnn.predict import DEFAULT_CHECKPOINT_PATH, load_model, predict_mask
from src.patchcore_backend import run_pipeline_with_features
from src.yolo_backend import get_yolo_status, run_yolo_pipeline


directory = "models/patchcore_bottle"
cnn_checkpoint_path = os.getenv("CNN_MODEL_PATH", str(DEFAULT_CHECKPOINT_PATH))
defect_classifier_path = os.getenv("DEFECT_CLASSIFIER_PATH", str(DEFAULT_CLASSIFIER_PATH))
default_backend = os.getenv("DETECTOR_BACKEND", "patchcore").strip().lower()

_cnn_bundle = None
_defect_classifier_bundle = None


def _get_cnn_bundle():
    global _cnn_bundle
    if _cnn_bundle is None:
        _cnn_bundle = load_model(cnn_checkpoint_path)
    return _cnn_bundle


def _get_defect_classifier_bundle():
    global _defect_classifier_bundle
    if _defect_classifier_bundle is None and Path(defect_classifier_path).exists():
        _defect_classifier_bundle = load_defect_classifier(defect_classifier_path)
    return _defect_classifier_bundle


def get_available_models() -> dict[str, dict[str, object]]:
    """Retourne l'état de disponibilité des backends PatchCore et YOLO."""
    patchcore_dir = Path(os.getenv("MODEL_PATH", directory))
    patchcore_ready = (patchcore_dir / "config.json").is_file() and (
        patchcore_dir / "memory_bank.pt"
    ).is_file()
    return {
        "patchcore": {
            "available": patchcore_ready,
            "model_dir": str(patchcore_dir),
            "defect_classifier_available": Path(defect_classifier_path).is_file(),
            "cnn_fallback_available": Path(cnn_checkpoint_path).is_file(),
        },
        "yolo": get_yolo_status(),
    }


def _normalize_patchcore_score(raw_score: float, threshold: float) -> float:
    """Normalise le score brut PatchCore (distance L2 >= 0) dans [0, 1].

    Utilise une sigmoïde centrée sur le seuil image (score = 0.5 au seuil),
    de sorte que < 0.5 correspond à normal et >= 0.5 à défectueux.
    """
    scale = max(abs(threshold) * 0.25, 1e-6)
    z = max(-60.0, min(60.0, (raw_score - threshold) / scale))
    return 1.0 / (1.0 + math.exp(-z))


def _predict_patchcore(image_bytes: bytes) -> dict:
    (
        image_label,
        image_score,
        mask_image,
        overlay_image,
        embeddings,
        anomaly_maps,
        config,
    ) = run_pipeline_with_features(image_bytes, directory, True)

    # Convertir le tenseur en entier Python
    if isinstance(image_label, torch.Tensor):
        image_label = image_label.item()

    # Convertir la classe numérique en statut textuel et classifier le type de défaut
    if image_label == 1:
        status = "defective"
        clf_bundle = _get_defect_classifier_bundle()
        if clf_bundle is not None:
            clf_result = predict_defect_type(
                embeddings=embeddings,
                anomaly_maps=anomaly_maps,
                pixel_threshold=float(config["pixel_threshold"]),
                patch_grid=tuple(config["patch_grid"]),
                classifier_bundle=clf_bundle,
            )
            defect_type = clf_result["categorie"]
        else:
            cnn_result = predict_mask(mask_image, model_bundle=_get_cnn_bundle())
            defect_type = cnn_result["categorie"]
    else:
        status = "not_defective"
        defect_type = "good"

    normalized_score = _normalize_patchcore_score(
        float(image_score), float(config["image_threshold"])
    )

    return {
        "status": status,
        "anomaly_score": normalized_score,
        "defect_type": defect_type,
        "mask": encode_image(mask_image),
        "image": encode_image(overlay_image),
    }


def _predict_yolo(image_bytes: bytes) -> dict:
    image_label, image_score, defect_type, mask_image, overlay_image = run_yolo_pipeline(
        image_bytes
    )
    status = "defective" if image_label == 1 else "not_defective"

    return {
        "status": status,
        "anomaly_score": float(image_score),
        "defect_type": defect_type,
        "mask": encode_image(mask_image),
        "image": encode_image(overlay_image),
    }


def predict(image_bytes: bytes, model: str | None = None) -> dict:
    backend = (model or default_backend).strip().lower()
    if backend == "patchcore":
        return _predict_patchcore(image_bytes)
    if backend == "yolo":
        return _predict_yolo(image_bytes)
    raise ValueError(
        f"Modèle non pris en charge : '{backend}'. Valeurs attendues : 'patchcore' ou 'yolo'."
    )
