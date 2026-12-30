"""Entraînement YOLO strictly from-scratch (pretrained=False) sur MVTec AD (bottle).

Stage 1 (product) : YOLO11-Detect pour détecter le produit (bouteille) dans l'image.
Stage 2 (defect)  : YOLO11-Seg pour détecter s'il y a un défaut et segmenter la partie du défaut.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEFECT_EPOCHS,
    DEFAULT_IMG_SIZE,
    DEFAULT_PRODUCT_EPOCHS,
    DEFECT_SEG_DIR,
    PRODUCT_DET_DIR,
    RUNS_DIR,
)


def _select_device(requested: str | None) -> str | int:
    if requested:
        return requested
    return 0 if torch.cuda.is_available() else "cpu"


def _build_arch_yaml(family: str, scale: str, task: str) -> str:
    """Retourne le fichier YAML d'architecture (sans aucun poids pré-entraîné)."""
    suffix = "-seg" if task == "segment" else ""
    return f"{family}{scale}{suffix}.yaml"


def train_product_detector(args: argparse.Namespace) -> Path:
    data_yaml = PRODUCT_DET_DIR / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"{data_yaml} introuvable. Lancez d'abord : python src/prepare_dataset.py"
        )

    arch_yaml = _build_arch_yaml(args.family, args.scale, task="detect")
    print(f"\n[Stage 1 - Product Detect] Architecture: {arch_yaml} | pretrained=False")
    model = YOLO(arch_yaml)

    results = model.train(
        data=str(data_yaml),
        epochs=args.product_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=_select_device(args.device),
        workers=args.workers,
        pretrained=False,
        project=str(RUNS_DIR),
        name="product_det",
        exist_ok=True,
        cos_lr=True,
        warmup_epochs=5.0,
        patience=35,
        degrees=10.0,
        translate=0.10,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.8,
        hsv_h=0.015,
        hsv_s=0.30,
        hsv_v=0.30,
    )
    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print(f"[Stage 1 terminé] Meilleur modèle : {best_pt}")
    return best_pt


def train_defect_segmenter(args: argparse.Namespace) -> Path:
    data_yaml = DEFECT_SEG_DIR / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"{data_yaml} introuvable. Lancez d'abord : python src/prepare_dataset.py"
        )

    arch_yaml = _build_arch_yaml(args.family, args.scale, task="segment")
    print(f"\n[Stage 2 - Defect Seg] Architecture: {arch_yaml} | pretrained=False")
    model = YOLO(arch_yaml)

    results = model.train(
        data=str(data_yaml),
        epochs=args.defect_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=_select_device(args.device),
        workers=args.workers,
        pretrained=False,
        project=str(RUNS_DIR),
        name="defect_seg",
        exist_ok=True,
        cos_lr=True,
        warmup_epochs=5.0,
        patience=50,
        degrees=15.0,
        translate=0.08,
        scale=0.25,
        fliplr=0.5,
        flipud=0.2,
        mosaic=0.6,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.25,
        hsv_v=0.25,
        overlap_mask=True,
    )
    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print(f"[Stage 2 terminé] Meilleur modèle : {best_pt}")
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entraîne YOLO11/YOLOv8 from-scratch sur MVTec AD bottle."
    )
    parser.add_argument(
        "--stage",
        choices=["product", "defect", "all"],
        default="all",
        help="Modèle à entraîner : product, defect ou all.",
    )
    parser.add_argument("--family", choices=["yolo11", "yolov8"], default="yolo11")
    parser.add_argument("--scale", choices=["n", "s", "m"], default="n")
    parser.add_argument("--product-epochs", type=int, default=DEFAULT_PRODUCT_EPOCHS)
    parser.add_argument("--defect-epochs", type=int, default=DEFAULT_DEFECT_EPOCHS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.stage in ("product", "all"):
        train_product_detector(args)
    if args.stage in ("defect", "all"):
        train_defect_segmenter(args)


if __name__ == "__main__":
    main()
