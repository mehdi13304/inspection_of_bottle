"""Évaluation complète du modèle YOLO-Seg sur le split test réel (MVTec AD bottle).

Calcule :
- Métriques YOLO officielles (Box mAP50, Mask mAP50, Mask mAP50-95)
- Détection d'anomalie au niveau image (GOOD vs DEFECT : Accuracy, Precision, Recall, F1, ROC-AUC)
- Localisation pixel par pixel sur les défauts (Mean IoU, Mean Dice)
- Sauvegarde des comparaisons visuelles (Image | Vérité terrain | Prédiction YOLO-Seg)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from ultralytics import YOLO

from config import (
    DEFECT_CLASSES,
    DEFECT_CONF_THRESH,
    DEFECT_IOU_THRESH,
    DEFECT_SEG_DIR,
    OUTPUTS_DIR,
    RUNS_DIR,
)
from utils import imread_unicode, imwrite_unicode

CLASS_COLORS = {
    0: (0, 0, 255),     # broken_large -> Rouge
    1: (0, 165, 255),   # broken_small -> Orange
    2: (255, 0, 255),   # contamination -> Magenta
}


def _compute_iou_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    pred_b = pred_mask > 0
    gt_b = gt_mask > 0
    inter = float(np.logical_and(pred_b, gt_b).sum())
    union = float(np.logical_or(pred_b, gt_b).sum())
    denom = float(pred_b.sum() + gt_b.sum())
    iou = inter / union if union > 0 else 1.0
    dice = (2.0 * inter) / denom if denom > 0 else 1.0
    return iou, dice


def evaluate(
    weights_path: Path,
    conf_thresh: float = DEFECT_CONF_THRESH,
    iou_thresh: float = DEFECT_IOU_THRESH,
    imgsz: int = 640,
    save_visuals: bool = True,
) -> dict:
    if not weights_path.exists():
        raise FileNotFoundError(f"Poids introuvables : {weights_path}")

    manifest_path = DEFECT_SEG_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifeste introuvable : {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_items = manifest["test_manifest"]
    test_img_dir = DEFECT_SEG_DIR / "images" / "test"

    model = YOLO(str(weights_path))

    # 1. Métriques officielles YOLO sur le split test
    val_res = model.val(
        data=str(DEFECT_SEG_DIR / "data.yaml"),
        split="test",
        imgsz=imgsz,
        conf=conf_thresh,
        iou=iou_thresh,
        verbose=False,
    )

    y_true_bin: list[int] = []
    y_pred_bin: list[int] = []
    y_score_bin: list[float] = []
    ious: list[float] = []
    dices: list[float] = []
    cls_correct = 0
    cls_total = 0

    vis_dir = OUTPUTS_DIR / "eval_visuals"
    if save_visuals:
        vis_dir.mkdir(parents=True, exist_ok=True)

    for item in test_items:
        img_path = test_img_dir / item["file"]
        img = imread_unicode(img_path)
        h, w = img.shape[:2]
        is_defect_gt = item["label"] != "good"

        preds = model.predict(
            source=img,
            imgsz=imgsz,
            conf=conf_thresh,
            iou=iou_thresh,
            verbose=False,
        )
        res = preds[0]

        pred_union_mask = np.zeros((h, w), dtype=np.uint8)
        max_conf = 0.0
        top_cls_id = None

        overlay = img.copy()
        if res.boxes is not None and len(res.boxes) > 0:
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            best_idx = int(np.argmax(confs))
            max_conf = float(confs[best_idx])
            top_cls_id = int(clss[best_idx])

            if res.masks is not None:
                masks_np = res.masks.data.cpu().numpy()
                for m_idx, raw_m in enumerate(masks_np):
                    resized_m = cv2.resize(
                        raw_m, (w, h), interpolation=cv2.INTER_NEAREST
                    )
                    m_bin = (resized_m > 0.5).astype(np.uint8)
                    pred_union_mask = np.maximum(pred_union_mask, m_bin * 255)
                    color = CLASS_COLORS.get(int(clss[m_idx]), (0, 0, 255))
                    overlay[m_bin > 0] = (
                        0.55 * overlay[m_bin > 0] + 0.45 * np.array(color)
                    ).astype(np.uint8)

        is_defect_pred = max_conf >= conf_thresh
        y_true_bin.append(1 if is_defect_gt else 0)
        y_pred_bin.append(1 if is_defect_pred else 0)
        y_score_bin.append(max_conf)

        gt_mask = np.zeros((h, w), dtype=np.uint8)
        if is_defect_gt:
            gt_mask = imread_unicode(Path(item["mask"]), cv2.IMREAD_GRAYSCALE)
            iou, dice = _compute_iou_dice(pred_union_mask, gt_mask)
            ious.append(iou)
            dices.append(dice)
            cls_total += 1
            if top_cls_id is not None and DEFECT_CLASSES[top_cls_id] == item["label"]:
                cls_correct += 1

        if save_visuals:
            gt_vis = img.copy()
            gt_vis[gt_mask > 127] = (
                0.5 * gt_vis[gt_mask > 127] + 0.5 * np.array([0, 255, 0])
            ).astype(np.uint8)
            cv2.putText(
                gt_vis,
                f"GT: {item['label']}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 180, 0) if not is_defect_gt else (0, 0, 220),
                3,
            )
            pred_label = (
                f"PRED: {DEFECT_CLASSES[top_cls_id]} ({max_conf:.2f})"
                if is_defect_pred and top_cls_id is not None
                else f"PRED: good ({max_conf:.2f})"
            )
            cv2.putText(
                overlay,
                pred_label,
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 180, 0) if not is_defect_pred else (0, 0, 255),
                3,
            )
            panel = np.hstack([gt_vis, overlay])
            panel_small = cv2.resize(panel, (1200, 600))
            imwrite_unicode(vis_dir / item["file"], panel_small)

    roc_auc = (
        float(roc_auc_score(y_true_bin, y_score_bin))
        if len(set(y_true_bin)) > 1
        else None
    )

    metrics = {
        "image_level_anomaly_detection": {
            "num_test_images": len(test_items),
            "accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
            "precision": float(precision_score(y_true_bin, y_pred_bin, zero_division=0)),
            "recall": float(recall_score(y_true_bin, y_pred_bin, zero_division=0)),
            "f1_score": float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),
            "roc_auc": roc_auc,
            "confusion_matrix_good_vs_defect": confusion_matrix(
                y_true_bin, y_pred_bin
            ).tolist(),
        },
        "defect_type_classification": {
            "accuracy_on_defective": float(cls_correct / cls_total)
            if cls_total > 0
            else 0.0,
            "correct": cls_correct,
            "total": cls_total,
        },
        "pixel_localization": {
            "mean_iou_defects": float(np.mean(ious)) if ious else 0.0,
            "mean_dice_defects": float(np.mean(dices)) if dices else 0.0,
        },
        "yolo_val_test_split": {
            "box_map50": float(val_res.box.map50),
            "box_map50_95": float(val_res.box.map),
            "mask_map50": float(val_res.seg.map50),
            "mask_map50_95": float(val_res.seg.map),
        },
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUTS_DIR / "eval_metrics.json"
    out_json.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Résultats sur le split TEST réel ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évalue le modèle YOLO-Seg entraîné from-scratch sur MVTec test."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=RUNS_DIR / "defect_seg" / "weights" / "best.pt",
    )
    parser.add_argument("--conf", type=float, default=DEFECT_CONF_THRESH)
    parser.add_argument("--iou", type=float, default=DEFECT_IOU_THRESH)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-visuals", action="store_true")
    args = parser.parse_args()

    evaluate(
        weights_path=args.weights,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        save_visuals=not args.no_visuals,
    )


if __name__ == "__main__":
    main()
