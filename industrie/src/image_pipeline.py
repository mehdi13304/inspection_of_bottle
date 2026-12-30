"""Pipeline image complet : Détection de produits (Stage 1) + Segmentation des défauts YOLO-Seg (Stage 2).

Usage :
    python src/image_pipeline.py --source chemin/vers/image.png
    python src/image_pipeline.py --source datasets/defect_seg/images/test --output outputs/image_predictions
    python src/image_pipeline.py --source bottle/test/broken_large/000.png --direct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    DEFECT_CLASSES,
    DEFECT_CONF_THRESH,
    DEFECT_IOU_THRESH,
    OUTPUTS_DIR,
    PRODUCT_CONF_THRESH,
    ROI_PADDING_RATIO,
    RUNS_DIR,
)
from utils import crop_square_roi, imread_unicode, imwrite_unicode

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

CLASS_COLORS = {
    0: (0, 0, 255),     # broken_large -> Rouge
    1: (0, 165, 255),   # broken_small -> Orange
    2: (255, 0, 255),   # contamination -> Magenta
}


def _detect_bottles_opencv(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Détecteur de secours par segmentation adaptative OpenCV (sans poids pré-entraînés)."""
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


def _collect_images(source: Path) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(f"Source introuvable : {source}")
    if source.is_file():
        return [source]
    images = sorted(
        p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"Aucune image trouvée dans : {source}")
    return images


def _inspect_single_image(
    image: np.ndarray,
    product_model: YOLO | None,
    defect_model: YOLO,
    product_conf: float,
    defect_conf: float,
    defect_iou: float,
    imgsz: int,
    direct: bool,
    opencv_fallback: bool,
) -> tuple[np.ndarray, list[dict]]:
    h, w = image.shape[:2]
    vis = image.copy()

    # --- Stage 1 : Détection des produits (ou image entière en mode --direct) ---
    detected_products: list[tuple[int, tuple[int, int, int, int], float]] = []
    if direct:
        detected_products.append((1, (0, 0, w, h), 1.0))
    elif product_model is not None:
        res = product_model.predict(
            source=image,
            conf=product_conf,
            imgsz=imgsz,
            verbose=False,
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for idx, (box, pconf) in enumerate(zip(boxes_xyxy, confs), start=1):
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 + 10 and y2 > y1 + 10:
                    detected_products.append((idx, (x1, y1, x2, y2), float(pconf)))
    elif opencv_fallback:
        for idx, box in enumerate(_detect_bottles_opencv(image), start=1):
            detected_products.append((idx, box, 1.0))

    # --- Stage 2 : Segmentation des défauts sur chaque produit détecté ---
    product_results: list[dict] = []
    for prod_id, bbox, prod_conf in detected_products:
        if direct:
            roi = image
            rx1, ry1, rx2, ry2 = 0, 0, w, h
        else:
            roi, (rx1, ry1, rx2, ry2) = crop_square_roi(
                image, bbox, padding_ratio=ROI_PADDING_RATIO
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

        defect_cls: str | None = None
        defect_conf_score = 0.0
        detected_defects: list[dict] = []

        if d_res.boxes is not None and len(d_res.boxes) > 0:
            confs = d_res.boxes.conf.cpu().numpy()
            clss = d_res.boxes.cls.cpu().numpy().astype(int)
            best_i = int(np.argmax(confs))
            defect_conf_score = float(confs[best_i])
            defect_cls = DEFECT_CLASSES[int(clss[best_i])]

            for c_id, c_conf in zip(clss, confs):
                detected_defects.append(
                    {
                        "class": DEFECT_CLASSES[int(c_id)],
                        "confidence": round(float(c_conf), 4),
                    }
                )

            if d_res.masks is not None:
                masks_np = d_res.masks.data.cpu().numpy()
                for m_idx, raw_m in enumerate(masks_np):
                    m_roi = cv2.resize(
                        raw_m, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST
                    )
                    m_valid = m_roi[:valid_h, :valid_w] > 0.5
                    if not np.any(m_valid):
                        continue
                    color = np.array(
                        CLASS_COLORS.get(int(clss[m_idx]), (0, 0, 255)),
                        dtype=np.float32,
                    )
                    patch = vis[ry1:ry2, rx1:rx2]
                    patch[m_valid] = np.clip(
                        0.50 * patch[m_valid].astype(np.float32) + 0.50 * color,
                        0,
                        255,
                    ).astype(np.uint8)

        is_defective = defect_cls is not None
        x1, y1, x2, y2 = bbox
        box_color = (0, 0, 255) if is_defective else (0, 200, 0)
        if not direct:
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 3)

        tag = (
            f"#{prod_id} | DEFECT: {defect_cls} ({defect_conf_score:.2f})"
            if is_defective
            else f"#{prod_id} | OK"
        )
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ty = max(th + 10, y1 if not direct else th + 10)
        tx = x1 if not direct else 10
        cv2.rectangle(vis, (tx, ty - th - 10), (tx + tw + 10, ty), box_color, -1)
        cv2.putText(
            vis,
            tag,
            (tx + 5, ty - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        product_results.append(
            {
                "product_id": prod_id,
                "bbox_xyxy": [x1, y1, x2, y2],
                "product_confidence": round(prod_conf, 4),
                "status": "DEFECT" if is_defective else "OK",
                "top_defect": defect_cls,
                "max_defect_confidence": round(defect_conf_score, 4),
                "defects": detected_defects,
            }
        )

    return vis, product_results


def run_image_pipeline(
    source: Path,
    output: Path,
    report_json: Path,
    product_weights: Path,
    defect_weights: Path,
    product_conf: float = PRODUCT_CONF_THRESH,
    defect_conf: float = DEFECT_CONF_THRESH,
    defect_iou: float = DEFECT_IOU_THRESH,
    imgsz: int = 640,
    direct: bool = False,
    opencv_fallback: bool = False,
) -> dict:
    if not defect_weights.exists():
        raise FileNotFoundError(f"Modèle défaut introuvable : {defect_weights}")
    if not direct and not opencv_fallback and not product_weights.exists():
        raise FileNotFoundError(
            f"Modèle produit introuvable : {product_weights} (utilisez --direct ou --opencv-fallback)"
        )

    image_paths = _collect_images(source)
    single_file_output = source.is_file() and output.suffix.lower() in IMAGE_EXTENSIONS

    product_model = None if (direct or opencv_fallback) else YOLO(str(product_weights))
    defect_model = YOLO(str(defect_weights))

    entries: list[dict] = []
    for img_path in image_paths:
        image = imread_unicode(img_path)
        vis, products = _inspect_single_image(
            image=image,
            product_model=product_model,
            defect_model=defect_model,
            product_conf=product_conf,
            defect_conf=defect_conf,
            defect_iou=defect_iou,
            imgsz=imgsz,
            direct=direct,
            opencv_fallback=opencv_fallback,
        )

        out_path = output if single_file_output else (output / img_path.name)
        imwrite_unicode(out_path, vis)

        has_defect = any(p["status"] == "DEFECT" for p in products)
        entries.append(
            {
                "image": str(img_path),
                "output_image": str(out_path),
                "image_status": "DEFECT" if has_defect else "OK",
                "num_products": len(products),
                "products": products,
            }
        )

    report = {
        "source": str(source),
        "mode": "direct" if direct else ("opencv_fallback" if opencv_fallback else "two_stage"),
        "total_images": len(entries),
        "defective_images": sum(1 for e in entries if e["image_status"] == "DEFECT"),
        "results": entries,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Images annotées enregistrées dans : {output}")
    print(f"Rapport d'inspection enregistré : {report_json}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inférence sur image YOLO (produit + défauts) entraîné from-scratch."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Chemin vers une image ou un dossier d'images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUTS_DIR / "image_predictions",
        help="Dossier de sortie (ou fichier image si --source est un fichier).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=OUTPUTS_DIR / "image_report.json",
    )
    parser.add_argument(
        "--product-weights",
        type=Path,
        default=RUNS_DIR / "product_det" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--defect-weights",
        type=Path,
        default=RUNS_DIR / "defect_seg" / "weights" / "best.pt",
    )
    parser.add_argument("--product-conf", type=float, default=PRODUCT_CONF_THRESH)
    parser.add_argument("--defect-conf", type=float, default=DEFECT_CONF_THRESH)
    parser.add_argument("--defect-iou", type=float, default=DEFECT_IOU_THRESH)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Applique directement Stage 2 (defect_seg) sur l'image entière sans Stage 1.",
    )
    parser.add_argument(
        "--opencv-fallback",
        action="store_true",
        help="Utilise OpenCV pour détecter la bouteille sans Stage 1 YOLO.",
    )
    args = parser.parse_args()

    run_image_pipeline(
        source=args.source,
        output=args.output,
        report_json=args.report,
        product_weights=args.product_weights,
        defect_weights=args.defect_weights,
        product_conf=args.product_conf,
        defect_conf=args.defect_conf,
        defect_iou=args.defect_iou,
        imgsz=args.imgsz,
        direct=args.direct,
        opencv_fallback=args.opencv_fallback,
    )


if __name__ == "__main__":
    main()
