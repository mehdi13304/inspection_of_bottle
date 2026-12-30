"""Backend YOLO (Stage 1: détection bouteille + Stage 2: segmentation défaut).

Produit les mêmes sorties que le pipeline PatchCore pour l'API et l'interface Streamlit :
- image_label : int (1 = défectueuse, 0 = saine)
- image_score : float entre 0 et 1 (confiance maximale du défaut, ou 0.0 si saine)
- defect_type : "broken_large" | "broken_small" | "contamination" | "good"
- mask_image  : ndarray BGR/RGB uint8 (H, W, 3) binaire {0, 255}
- overlay_image : ndarray BGR uint8 (H, W, 3) avec masque rouge superposé
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDUSTRIE_DIR = PROJECT_ROOT / "industrie"

DEFAULT_PRODUCT_WEIGHTS = INDUSTRIE_DIR / "runs" / "product_det" / "weights" / "best.pt"
DEFAULT_DEFECT_WEIGHTS = INDUSTRIE_DIR / "runs" / "defect_seg" / "weights" / "best.pt"

DEFECT_CLASSES: list[str] = ["broken_large", "broken_small", "contamination"]

DEFAULT_IMG_SIZE = 640
DEFAULT_PRODUCT_CONF = 0.45
DEFAULT_DEFECT_CONF = 0.30
DEFAULT_DEFECT_IOU = 0.45
DEFAULT_ROI_PADDING = 0.12

# Overlay rouge en BGR (identique au style PatchCore)
OVERLAY_COLOR_BGR = np.array([0, 0, 255], dtype=np.float32)

_MODEL_CACHE: dict[tuple[str, float], object] = {}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_weights_paths(
    product_weights: str | Path | None = None,
    defect_weights: str | Path | None = None,
) -> tuple[Path, Path]:
    prod = Path(product_weights or os.getenv("YOLO_PRODUCT_WEIGHTS", str(DEFAULT_PRODUCT_WEIGHTS)))
    defect = Path(defect_weights or os.getenv("YOLO_DEFECT_WEIGHTS", str(DEFAULT_DEFECT_WEIGHTS)))
    return prod, defect


def get_yolo_status(
    product_weights: str | Path | None = None,
    defect_weights: str | Path | None = None,
) -> dict[str, object]:
    """Retourne l'état de disponibilité du backend YOLO (sans charger les modèles)."""
    prod_path, defect_path = _resolve_weights_paths(product_weights, defect_weights)
    direct = _env_flag("YOLO_DIRECT", False)
    opencv_fallback = _env_flag("YOLO_OPENCV_FALLBACK", False)
    ultralytics_installed = importlib.util.find_spec("ultralytics") is not None
    prod_ok = prod_path.is_file() or direct or opencv_fallback
    defect_ok = defect_path.is_file()

    return {
        "available": bool(ultralytics_installed and prod_ok and defect_ok),
        "ultralytics_installed": ultralytics_installed,
        "product_weights": str(prod_path),
        "product_weights_exists": prod_path.is_file(),
        "defect_weights": str(defect_path),
        "defect_weights_exists": defect_ok,
        "direct": direct,
        "opencv_fallback": opencv_fallback,
    }


def _load_yolo_model(weights_path: Path, stage_label: str):
    if not weights_path.is_file():
        hint = (
            "Lancer l'entraînement Stage 2 : python industrie/src/train.py --stage defect"
            if stage_label == "defect_seg"
            else "Lancer l'entraînement Stage 1 : python industrie/src/train.py --stage product"
        )
        raise FileNotFoundError(
            f"Poids YOLO ({stage_label}) introuvables : {weights_path}. {hint}"
        )

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as error:
        if error.name == "ultralytics":
            raise ImportError(
                "Le paquet 'ultralytics' n'est pas installé dans cet environnement Python. "
                "Installez-le avec : pip install ultralytics>=8.3.0"
            ) from error
        raise

    resolved = str(weights_path.resolve())
    mtime = weights_path.stat().st_mtime
    cache_key = (resolved, mtime)
    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = YOLO(resolved)
    return _MODEL_CACHE[cache_key]


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("fichier invalide : une image est attendue")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("fichier invalide : une image est attendue")
    return image


def _detect_bottles_opencv(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Détecteur de secours par contours OpenCV (identique à industrie/src/image_pipeline.py)."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    edges = cv2.Canny(blur, 30, 110)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    min_area = 0.015 * h * w
    max_area = 0.90 * h * w
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if min_area <= area <= max_area and 0.5 <= (bw / max(1, bh)) <= 2.0:
            boxes.append((x, y, x + bw, y + bh))
    return boxes


def _crop_square_roi(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding_ratio: float = DEFAULT_ROI_PADDING,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Découpe une ROI carrée centrée sur bbox avec marge, bornée à l'image."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    side = int(round(max(bw, bh) * (1.0 + 2.0 * padding_ratio)))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    rx1 = max(0, int(round(cx - side / 2.0)))
    ry1 = max(0, int(round(cy - side / 2.0)))
    rx2 = min(fw, rx1 + side)
    ry2 = min(fh, ry1 + side)
    rx1 = max(0, rx2 - side)
    ry1 = max(0, ry2 - side)

    roi = frame[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    if rh != rw:
        target = max(rh, rw)
        padded = np.full((target, target, 3), 255, dtype=roi.dtype)
        padded[:rh, :rw] = roi
        roi = padded
    return roi, (rx1, ry1, rx2, ry2)


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def run_yolo_pipeline(
    image_bytes: bytes,
    product_weights: str | Path | None = None,
    defect_weights: str | Path | None = None,
    product_conf: float | None = None,
    defect_conf: float | None = None,
    defect_iou: float | None = None,
    imgsz: int | None = None,
    direct: bool | None = None,
    opencv_fallback: bool | None = None,
    product_model=None,
    defect_model=None,
) -> tuple[int, float, str, np.ndarray, np.ndarray]:
    """Exécute le pipeline YOLO et retourne (label, score, defect_type, mask_bgr, overlay_bgr)."""
    image = _decode_image_bytes(image_bytes)
    h, w = image.shape[:2]

    prod_path, defect_path = _resolve_weights_paths(product_weights, defect_weights)
    direct = _env_flag("YOLO_DIRECT", False) if direct is None else direct
    opencv_fallback = (
        _env_flag("YOLO_OPENCV_FALLBACK", False)
        if opencv_fallback is None
        else opencv_fallback
    )
    product_conf = (
        float(os.getenv("YOLO_PRODUCT_CONF", DEFAULT_PRODUCT_CONF))
        if product_conf is None
        else product_conf
    )
    defect_conf = (
        float(os.getenv("YOLO_DEFECT_CONF", DEFAULT_DEFECT_CONF))
        if defect_conf is None
        else defect_conf
    )
    defect_iou = (
        float(os.getenv("YOLO_DEFECT_IOU", DEFAULT_DEFECT_IOU))
        if defect_iou is None
        else defect_iou
    )
    imgsz = int(os.getenv("YOLO_IMG_SIZE", DEFAULT_IMG_SIZE)) if imgsz is None else imgsz

    # Chargement des modèles (Stage 2 obligatoire, Stage 1 sauf --direct / --opencv-fallback)
    if defect_model is None:
        defect_model = _load_yolo_model(defect_path, stage_label="defect_seg")
    if product_model is None and not direct and not opencv_fallback:
        product_model = _load_yolo_model(prod_path, stage_label="product_det")

    # --- Stage 1 : Détection des bouteilles ---
    detected_boxes: list[tuple[int, int, int, int]] = []
    if direct:
        detected_boxes.append((0, 0, w, h))
    elif product_model is not None:
        res = product_model.predict(
            source=image,
            conf=product_conf,
            imgsz=imgsz,
            verbose=False,
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = _to_numpy(res.boxes.xyxy)
            for box in boxes_xyxy:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 + 10 and y2 > y1 + 10:
                    detected_boxes.append((x1, y1, x2, y2))
    elif opencv_fallback:
        detected_boxes.extend(_detect_bottles_opencv(image))

    # Repli automatique sur l'image entière si Stage 1 ne détecte aucune boîte
    # (ex. photo centrée MVTec AD où la bouteille occupe tout le cadre).
    used_full_frame = direct
    if not detected_boxes and not direct:
        detected_boxes.append((0, 0, w, h))
        used_full_frame = True

    # --- Stage 2 : Segmentation et classification des défauts ---
    global_mask = np.zeros((h, w), dtype=np.uint8)
    top_defect_cls: str | None = None
    max_defect_conf = 0.0

    for bbox in detected_boxes:
        if used_full_frame:
            roi = image
            rx1, ry1, rx2, ry2 = 0, 0, w, h
        else:
            roi, (rx1, ry1, rx2, ry2) = _crop_square_roi(
                image, bbox, padding_ratio=DEFAULT_ROI_PADDING
            )
            if roi.size == 0:
                continue

        roi_h, roi_w = roi.shape[:2]
        valid_h, valid_w = ry2 - ry1, rx2 - rx1

        d_res = defect_model.predict(
            source=roi,
            imgsz=imgsz,
            conf=defect_conf,
            iou=defect_iou,
            verbose=False,
        )[0]

        if d_res.boxes is None or len(d_res.boxes) == 0:
            continue

        confs = _to_numpy(d_res.boxes.conf).astype(np.float32)
        clss = _to_numpy(d_res.boxes.cls).astype(int)

        best_i = int(np.argmax(confs))
        best_conf = float(confs[best_i])
        best_cls_id = int(clss[best_i])
        if 0 <= best_cls_id < len(DEFECT_CLASSES) and best_conf > max_defect_conf:
            max_defect_conf = best_conf
            top_defect_cls = DEFECT_CLASSES[best_cls_id]

        if d_res.masks is not None and d_res.masks.data is not None:
            masks_np = _to_numpy(d_res.masks.data)
            for raw_m in masks_np:
                m_roi = cv2.resize(
                    raw_m.astype(np.float32),
                    (roi_w, roi_h),
                    interpolation=cv2.INTER_NEAREST,
                )
                m_valid = m_roi[:valid_h, :valid_w] > 0.5
                if np.any(m_valid):
                    global_mask[ry1:ry2, rx1:rx2][m_valid] = 255
        elif hasattr(d_res.boxes, "xyxy") and d_res.boxes.xyxy is not None:
            # Repli sur les boîtes englobantes si aucune sortie de masque n'est présente
            for box in _to_numpy(d_res.boxes.xyxy):
                bx1, by1, bx2, by2 = [int(round(v)) for v in box]
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(valid_w, bx2), min(valid_h, by2)
                if bx2 > bx1 and by2 > by1:
                    global_mask[ry1 + by1 : ry1 + by2, rx1 + bx1 : rx1 + bx2] = 255

    is_defective = top_defect_cls is not None
    image_label = 1 if is_defective else 0
    image_score = float(np.clip(max_defect_conf, 0.0, 1.0)) if is_defective else 0.0
    defect_type = top_defect_cls if is_defective else "good"

    # Masque binaire 3 canaux {0, 255} (même format visuel que PatchCore)
    mask_image = cv2.cvtColor(global_mask, cv2.COLOR_GRAY2BGR)

    # Superposition rouge semi-transparente (BGR pour cv2.imencode / ui/app.py)
    overlay_image = image.copy()
    defect_pixels = global_mask > 0
    if np.any(defect_pixels):
        overlay_image[defect_pixels] = np.clip(
            0.50 * overlay_image[defect_pixels].astype(np.float32) + 0.50 * OVERLAY_COLOR_BGR,
            0,
            255,
        ).astype(np.uint8)

    return image_label, image_score, defect_type, mask_image, overlay_image
