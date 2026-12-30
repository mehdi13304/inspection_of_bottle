"""Utilitaires partagés pour masques, extraction de bouteille et géométrie YOLO."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from config import BG_WHITE_THRESHOLD, MIN_BOTTLE_AREA_RATIO


def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Lit une image en gérant correctement les chemins Unicode sous Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    """Écrit une image en gérant correctement les chemins Unicode sous Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Échec d'encodage pour : {path}")
    encoded.tofile(str(path))


def extract_bottle_mask(
    img_bgr: np.ndarray,
    white_thresh: int = BG_WHITE_THRESHOLD,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extrait le masque binaire (0/255) et la bbox (x1, y1, x2, y2) de la bouteille."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    fg = (gray < white_thresh).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros((h, w), dtype=np.uint8), (0, 0, w, h)

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_BOTTLE_AREA_RATIO * h * w:
        return np.zeros((h, w), dtype=np.uint8), (0, 0, w, h)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
    x, y, bw, bh = cv2.boundingRect(largest)
    return mask, (x, y, x + bw, y + bh)


def mask_to_yolo_polygons(
    binary_mask: np.ndarray,
    min_area: float = 16.0,
) -> list[list[float]]:
    """Convertit un masque binaire (0/255) en polygones normalisés YOLO-Seg."""
    h, w = binary_mask.shape[:2]
    mask_u8 = (binary_mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons: list[list[float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.002 * peri, True)
        pts = approx.reshape(-1, 2)
        if len(pts) < 3:
            pts = cnt.reshape(-1, 2)
        if len(pts) < 3:
            continue

        coords: list[float] = []
        for px, py in pts:
            coords.append(float(np.clip(px / w, 0.0, 1.0)))
            coords.append(float(np.clip(py / h, 0.0, 1.0)))
        polygons.append(coords)
    return polygons


def write_yolo_seg_label(
    label_path: Path,
    entries: Iterable[tuple[int, list[float]]],
) -> None:
    """Écrit un fichier d'annotation YOLO-Seg (vide si aucun défaut)."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for cls_id, poly in entries:
        coord_str = " ".join(f"{v:.6f}" for v in poly)
        lines.append(f"{cls_id} {coord_str}")
    label_path.write_text("\n".join(lines), encoding="utf-8")


def write_yolo_det_label(
    label_path: Path,
    boxes: Iterable[tuple[int, float, float, float, float]],
) -> None:
    """Écrit un fichier d'annotation YOLO-Detect (cls cx cy w h normalisés)."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        for cls_id, cx, cy, bw, bh in boxes
    ]
    label_path.write_text("\n".join(lines), encoding="utf-8")


def crop_square_roi(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding_ratio: float = 0.12,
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
    # Ajuste si borné à droite/bas
    rx1 = max(0, rx2 - side)
    ry1 = max(0, ry2 - side)

    roi = frame[ry1:ry2, rx1:rx2]
    # Pad en carré blanc/neutre si la frame est plus petite que side
    rh, rw = roi.shape[:2]
    if rh != rw:
        target = max(rh, rw)
        padded = np.full((target, target, 3), 255, dtype=roi.dtype)
        padded[:rh, :rw] = roi
        roi = padded
    return roi, (rx1, ry1, rx2, ry2)
