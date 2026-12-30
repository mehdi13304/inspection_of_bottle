"""Prépare les datasets YOLO from-scratch à partir de MVTec AD (bottle).

Génère deux datasets sans aucune fuite de données (data leakage) :
1. datasets/defect_seg/ : segmentation des défauts (broken_large, broken_small, contamination)
   + images saines (labels vides) + défauts synthétiques générés UNIQUEMENT depuis le split train.
2. datasets/product_det/ : détection du produit (bottle) sur scènes synthétiques variées (Stage 1).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from config import (
    DEFECT_CLASSES,
    DEFECT_CLASS_TO_ID,
    DEFECT_SEG_DIR,
    DEFECT_SPLIT_RATIOS,
    GOOD_VAL_COUNT,
    MVTEC_BOTTLE_DIR,
    PRODUCT_CLASSES,
    PRODUCT_DET_DIR,
    PRODUCT_DET_TRAIN_SCENES,
    PRODUCT_DET_VAL_SCENES,
    RANDOM_SEED,
    SYNTHETIC_DEFECTS_PER_CLASS_TRAIN,
    SYNTHETIC_GOOD_AUG_TRAIN,
)
from utils import (
    extract_bottle_mask,
    imread_unicode,
    imwrite_unicode,
    mask_to_yolo_polygons,
    write_yolo_det_label,
    write_yolo_seg_label,
)


def _split_list_stratified(
    items: list[Path],
    ratios: dict[str, float],
    rng: random.Random,
) -> dict[str, list[Path]]:
    shuffled = list(items)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(round(n * ratios["train"])))
    n_val = max(1, int(round(n * ratios["val"])))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


_DRIVE_DUP_RE = re.compile(r"\s+\(\d+\)$")


def _filter_drive_duplicates(paths: list[Path]) -> list[Path]:
    """Ignore les doublons Google Drive du type '006 (1).png' pour éviter les erreurs et fuites."""
    kept: list[Path] = []
    skipped: list[str] = []
    for path in paths:
        if _DRIVE_DUP_RE.search(path.stem):
            skipped.append(path.name)
            continue
        kept.append(path)
    if skipped:
        preview = ", ".join(skipped[:5]) + (" ..." if len(skipped) > 5 else "")
        print(f"  [Info] {len(skipped)} doublon(s) Google Drive ignoré(s) : {preview}")
    return kept


def _find_first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.is_dir() and any(path.glob("*.png")):
            return path
    return None


def _collect_mvtec_splits(rng: random.Random) -> dict:
    """Construit le split stratifié et sans fuite de MVTec AD bottle.

    Accepte la structure MVTec standard (`train/good`, `test/...`) ainsi que
    la structure renommée (`good/good`, `defaut/...`).
    """
    train_good_dir = _find_first_existing(
        [
            MVTEC_BOTTLE_DIR / "train" / "good",
            MVTEC_BOTTLE_DIR / "good" / "good",
            MVTEC_BOTTLE_DIR / "good",
        ]
    )
    test_root = _find_first_existing([MVTEC_BOTTLE_DIR / "test", MVTEC_BOTTLE_DIR / "defaut"])
    if test_root is None:
        for candidate in (MVTEC_BOTTLE_DIR / "test", MVTEC_BOTTLE_DIR / "defaut"):
            if candidate.is_dir():
                test_root = candidate
                break

    if train_good_dir is None or test_root is None:
        raise FileNotFoundError(
            f"Structure MVTec AD introuvable dans {MVTEC_BOTTLE_DIR}. "
            "Attendu : train/good + test/ (ou good/good + defaut/)."
        )

    train_good = _filter_drive_duplicates(sorted(train_good_dir.glob("*.png")))
    test_good = _filter_drive_duplicates(sorted((test_root / "good").glob("*.png")))

    rng_good = random.Random(RANDOM_SEED)
    good_shuffled = list(train_good)
    rng_good.shuffle(good_shuffled)

    splits = {
        "train": {"good": good_shuffled[GOOD_VAL_COUNT:], "defects": []},
        "val": {"good": good_shuffled[:GOOD_VAL_COUNT], "defects": []},
        "test": {"good": test_good, "defects": []},
    }

    for defect_name in DEFECT_CLASSES:
        img_paths = _filter_drive_duplicates(sorted((test_root / defect_name).glob("*.png")))
        if not img_paths:
            raise FileNotFoundError(
                f"Aucune image trouvée pour '{defect_name}' dans {test_root / defect_name}"
            )
        part = _split_list_stratified(img_paths, DEFECT_SPLIT_RATIOS, rng)
        for split_name, paths in part.items():
            for img_path in paths:
                mask_path = (
                    MVTEC_BOTTLE_DIR
                    / "ground_truth"
                    / defect_name
                    / f"{img_path.stem}_mask.png"
                )
                if not mask_path.exists():
                    raise FileNotFoundError(f"Masque manquant : {mask_path}")
                splits[split_name]["defects"].append(
                    {
                        "image": img_path,
                        "mask": mask_path,
                        "class_name": defect_name,
                        "class_id": DEFECT_CLASS_TO_ID[defect_name],
                    }
                )
    return splits


def _apply_photometric_jitter(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Applique une légère variation de luminosité/contraste de façon symétrique."""
    alpha = rng.uniform(0.90, 1.10)
    beta = rng.uniform(-12.0, 12.0)
    out = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return out


def _random_rotate_flip(
    img: np.ndarray,
    mask: np.ndarray | None,
    rng: random.Random,
    max_angle: float = 25.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Applique rotation + flip symétrique à l'image et son masque éventuel."""
    h, w = img.shape[:2]
    angle = rng.uniform(-max_angle, max_angle)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    img_rot = cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    mask_rot = None
    if mask is not None:
        mask_rot = cv2.warpAffine(
            mask,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    if rng.random() < 0.5:
        img_rot = cv2.flip(img_rot, 1)
        if mask_rot is not None:
            mask_rot = cv2.flip(mask_rot, 1)
    return img_rot, mask_rot


def _synthesize_defect_sample(
    base_good_img: np.ndarray,
    base_bottle_mask: np.ndarray,
    src_defect_img: np.ndarray,
    src_defect_mask: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Copie-colle avec fusion douce un défaut réel sur une bouteille saine."""
    ys, xs = np.where(src_defect_mask > 127)
    if len(xs) == 0:
        return None

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad = 8
    sx1 = max(0, x1 - pad)
    sy1 = max(0, y1 - pad)
    sx2 = min(src_defect_img.shape[1], x2 + pad)
    sy2 = min(src_defect_img.shape[0], y2 + pad)

    patch_img = src_defect_img[sy1:sy2, sx1:sx2].copy()
    patch_msk = (src_defect_mask[sy1:sy2, sx1:sx2] > 127).astype(np.uint8) * 255

    # Transformation aléatoire du patch défaut
    scale = rng.uniform(0.80, 1.20)
    new_w = max(12, int(round(patch_img.shape[1] * scale)))
    new_h = max(12, int(round(patch_img.shape[0] * scale)))
    patch_img = cv2.resize(patch_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    patch_msk = cv2.resize(patch_msk, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    angle = rng.uniform(-30.0, 30.0)
    mat = cv2.getRotationMatrix2D((new_w / 2.0, new_h / 2.0), angle, 1.0)
    patch_img = cv2.warpAffine(
        patch_img, mat, (new_w, new_h), borderMode=cv2.BORDER_REFLECT_101
    )
    patch_msk = cv2.warpAffine(
        patch_msk, mat, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0
    )
    if (patch_msk > 127).sum() < 16:
        return None

    # Placement aléatoire à l'intérieur du masque de la bouteille cible
    H, W = base_good_img.shape[:2]
    b_ys, b_xs = np.where(base_bottle_mask > 127)
    if len(b_xs) == 0:
        return None

    for _ in range(15):
        idx = rng.randrange(len(b_xs))
        cx, cy = int(b_xs[idx]), int(b_ys[idx])
        tx1 = int(np.clip(cx - new_w // 2, 0, max(0, W - new_w)))
        ty1 = int(np.clip(cy - new_h // 2, 0, max(0, H - new_h)))
        tx2 = tx1 + new_w
        ty2 = ty1 + new_h
        if tx2 > W or ty2 > H:
            continue
        # Vérifie que le patch recouvre majoritairement la bouteille
        overlap = (base_bottle_mask[ty1:ty2, tx1:tx2] > 127) & (patch_msk > 127)
        if overlap.sum() >= 0.65 * (patch_msk > 127).sum():
            out_img = base_good_img.copy()
            alpha_hard = (patch_msk > 127).astype(np.float32)
            # Adoucit uniquement la bordure pour éviter les coutures artificielles
            alpha_soft = cv2.GaussianBlur(alpha_hard, (7, 7), 0)
            alpha_soft = np.maximum(alpha_soft, alpha_hard * 0.85)[..., None]

            roi = out_img[ty1:ty2, tx1:tx2].astype(np.float32)
            blended = roi * (1.0 - alpha_soft) + patch_img.astype(np.float32) * alpha_soft
            out_img[ty1:ty2, tx1:tx2] = np.clip(blended, 0, 255).astype(np.uint8)

            out_mask = np.zeros((H, W), dtype=np.uint8)
            out_mask[ty1:ty2, tx1:tx2] = np.where(overlap, 255, 0).astype(np.uint8)
            return out_img, out_mask
    return None


def _prepare_defect_seg_dataset(splits: dict, rng: random.Random) -> dict:
    """Construit datasets/defect_seg/ au format YOLO-Seg."""
    if DEFECT_SEG_DIR.exists():
        shutil.rmtree(DEFECT_SEG_DIR)

    stats = {}
    for split_name in ("train", "val", "test"):
        img_dir = DEFECT_SEG_DIR / "images" / split_name
        lbl_dir = DEFECT_SEG_DIR / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        count_good = 0
        count_defect_real = 0
        count_defect_synth = 0

        # 1) Images saines réelles
        for idx, p in enumerate(splits[split_name]["good"]):
            img = imread_unicode(p)
            stem = f"real_good_{idx:04d}"
            imwrite_unicode(img_dir / f"{stem}.png", img)
            write_yolo_seg_label(lbl_dir / f"{stem}.txt", [])
            count_good += 1

        # 2) Images défectueuses réelles
        for idx, item in enumerate(splits[split_name]["defects"]):
            img = imread_unicode(item["image"])
            msk = imread_unicode(item["mask"], cv2.IMREAD_GRAYSCALE)
            polys = mask_to_yolo_polygons(msk)
            stem = f"real_{item['class_name']}_{idx:04d}"
            imwrite_unicode(img_dir / f"{stem}.png", img)
            entries = [(item["class_id"], poly) for poly in polys]
            write_yolo_seg_label(lbl_dir / f"{stem}.txt", entries)
            count_defect_real += 1

        # 3) Synthèse et augmentations UNIQUEMENT sur train
        if split_name == "train":
            good_cache = []
            for p in splits["train"]["good"]:
                g_img = imread_unicode(p)
                g_msk, _ = extract_bottle_mask(g_img)
                good_cache.append((g_img, g_msk))

            # Augmentations équilibrées sur images saines (pour éviter biais de domaine)
            for idx in range(SYNTHETIC_GOOD_AUG_TRAIN):
                g_img, _ = rng.choice(good_cache)
                aug_img, _ = _random_rotate_flip(g_img, None, rng, max_angle=25.0)
                aug_img = _apply_photometric_jitter(aug_img, rng)
                stem = f"aug_good_{idx:04d}"
                imwrite_unicode(img_dir / f"{stem}.png", aug_img)
                write_yolo_seg_label(lbl_dir / f"{stem}.txt", [])
                count_good += 1

            # Groupement des défauts train par classe
            defects_by_cls: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {
                c: [] for c in DEFECT_CLASSES
            }
            for item in splits["train"]["defects"]:
                d_img = imread_unicode(item["image"])
                d_msk = imread_unicode(item["mask"], cv2.IMREAD_GRAYSCALE)
                defects_by_cls[item["class_name"]].append(
                    (d_img, d_msk, item["class_id"])
                )

            for cls_name in DEFECT_CLASSES:
                pool = defects_by_cls[cls_name]
                generated = 0
                attempts = 0
                while generated < SYNTHETIC_DEFECTS_PER_CLASS_TRAIN and attempts < SYNTHETIC_DEFECTS_PER_CLASS_TRAIN * 5:
                    attempts += 1
                    g_img, g_msk = rng.choice(good_cache)
                    d_img, d_msk, cls_id = rng.choice(pool)
                    res = _synthesize_defect_sample(g_img, g_msk, d_img, d_msk, rng)
                    if res is None:
                        continue
                    s_img, s_msk = res
                    s_img, s_msk = _random_rotate_flip(s_img, s_msk, rng, max_angle=25.0)
                    s_img = _apply_photometric_jitter(s_img, rng)
                    polys = mask_to_yolo_polygons(s_msk)
                    if not polys:
                        continue
                    stem = f"synth_{cls_name}_{generated:04d}"
                    imwrite_unicode(img_dir / f"{stem}.png", s_img)
                    write_yolo_seg_label(
                        lbl_dir / f"{stem}.txt", [(cls_id, poly) for poly in polys]
                    )
                    generated += 1
                    count_defect_synth += 1

        stats[split_name] = {
            "good": count_good,
            "defect_real": count_defect_real,
            "defect_synth": count_defect_synth,
            "total": count_good + count_defect_real + count_defect_synth,
        }

    data_yaml = {
        "path": str(DEFECT_SEG_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(DEFECT_CLASSES),
        "names": {i: name for i, name in enumerate(DEFECT_CLASSES)},
    }
    (DEFECT_SEG_DIR / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )
    return stats


def _make_conveyor_background(width: int, height: int, rng: random.Random) -> np.ndarray:
    """Génère un fond synthétique neutre ou type tapis convoyeur industriel."""
    mode = rng.choice(["solid", "gradient", "textured"])
    base_val = rng.randint(150, 245)
    bg = np.full((height, width, 3), base_val, dtype=np.float32)

    if mode == "gradient":
        grad = np.linspace(rng.uniform(-25, 0), rng.uniform(0, 25), width, dtype=np.float32)
        bg += grad[None, :, None]
    elif mode == "textured":
        noise = rng.normalvariate if False else None  # évite lint
        del noise
        np_rng = np.random.default_rng(rng.randrange(1_000_000))
        tex = np_rng.normal(0, rng.uniform(4.0, 10.0), (height, width, 1)).astype(np.float32)
        bg += tex
        # Lignes légères horizontales simulant un convoyeur
        for y in range(0, height, rng.randint(60, 120)):
            cv2.line(bg, (0, y), (width, y), (base_val - 18, base_val - 18, base_val - 18), 2)

    return np.clip(bg, 0, 255).astype(np.uint8)


def _compose_scene(
    bottle_pool: list[tuple[np.ndarray, np.ndarray]],
    rng: random.Random,
    scene_w: int = 960,
    scene_h: int = 640,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Compose une scène contenant 1 à 3 bouteilles sans chevauchement excessif."""
    canvas = _make_conveyor_background(scene_w, scene_h, rng)
    num_bottles = rng.choice([1, 1, 2, 2, 3])
    placed_boxes: list[tuple[int, int, int, int]] = []
    yolo_boxes: list[tuple[int, float, float, float, float]] = []

    for _ in range(num_bottles):
        b_img, b_msk = rng.choice(bottle_pool)
        ys, xs = np.where(b_msk > 127)
        if len(xs) == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        crop_img = b_img[y1:y2, x1:x2]
        crop_msk = b_msk[y1:y2, x1:x2]

        target_size = rng.randint(170, 420)
        aspect = crop_img.shape[1] / max(1, crop_img.shape[0])
        if aspect >= 1.0:
            nw, nh = target_size, max(32, int(round(target_size / aspect)))
        else:
            nh, nw = target_size, max(32, int(round(target_size * aspect)))

        r_img = cv2.resize(crop_img, (nw, nh), interpolation=cv2.INTER_AREA)
        r_msk = cv2.resize(crop_msk, (nw, nh), interpolation=cv2.INTER_NEAREST)

        # Essaie de placer sans recouvrir fortement une autre bouteille
        for _try in range(12):
            px = rng.randint(0, max(0, scene_w - nw))
            py = rng.randint(0, max(0, scene_h - nh))
            cand = (px, py, px + nw, py + nh)
            too_close = False
            for ox1, oy1, ox2, oy2 in placed_boxes:
                ix1, iy1 = max(cand[0], ox1), max(cand[1], oy1)
                ix2, iy2 = min(cand[2], ox2), min(cand[3], oy2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    if inter > 0.20 * min(nw * nh, (ox2 - ox1) * (oy2 - oy1)):
                        too_close = True
                        break
            if not too_close:
                alpha = cv2.GaussianBlur((r_msk > 127).astype(np.float32), (5, 5), 0)[..., None]
                roi = canvas[py : py + nh, px : px + nw].astype(np.float32)
                canvas[py : py + nh, px : px + nw] = np.clip(
                    roi * (1.0 - alpha) + r_img.astype(np.float32) * alpha, 0, 255
                ).astype(np.uint8)
                placed_boxes.append(cand)
                cx = (px + nw / 2.0) / scene_w
                cy = (py + nh / 2.0) / scene_h
                bw = nw / scene_w
                bh = nh / scene_h
                yolo_boxes.append((0, cx, cy, bw, bh))
                break

    return canvas, yolo_boxes


def _prepare_product_det_dataset(splits: dict, rng: random.Random) -> dict:
    """Construit datasets/product_det/ pour la détection de bouteilles from-scratch."""
    if PRODUCT_DET_DIR.exists():
        shutil.rmtree(PRODUCT_DET_DIR)

    stats = {}
    counts_by_split = {
        "train": PRODUCT_DET_TRAIN_SCENES,
        "val": PRODUCT_DET_VAL_SCENES,
    }
    for split_name, n_scenes in counts_by_split.items():
        img_dir = PRODUCT_DET_DIR / "images" / split_name
        lbl_dir = PRODUCT_DET_DIR / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        # Pool issu uniquement du même split (good + défectueuses)
        source_paths = list(splits[split_name]["good"]) + [
            item["image"] for item in splits[split_name]["defects"]
        ]
        bottle_pool = []
        for p in source_paths:
            img = imread_unicode(p)
            msk, _ = extract_bottle_mask(img)
            if (msk > 127).sum() > 0:
                bottle_pool.append((img, msk))

        for idx in range(n_scenes):
            scene_img, boxes = _compose_scene(bottle_pool, rng)
            stem = f"scene_{split_name}_{idx:04d}"
            imwrite_unicode(img_dir / f"{stem}.jpg", scene_img)
            write_yolo_det_label(lbl_dir / f"{stem}.txt", boxes)

        stats[split_name] = n_scenes

    data_yaml = {
        "path": str(PRODUCT_DET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(PRODUCT_CLASSES),
        "names": {i: name for i, name in enumerate(PRODUCT_CLASSES)},
    }
    (PRODUCT_DET_DIR / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prépare les datasets YOLO (détection produit + segmentation défauts)."
    )
    parser.add_argument(
        "--skip-product",
        action="store_true",
        help="Ne génère pas le dataset product_det.",
    )
    args = parser.parse_args()

    if not MVTEC_BOTTLE_DIR.exists():
        raise FileNotFoundError(f"Dossier MVTec introuvable : {MVTEC_BOTTLE_DIR}")

    rng = random.Random(RANDOM_SEED)
    splits = _collect_mvtec_splits(rng)

    print("=== Split source MVTec AD (bottle) ===")
    for s in ("train", "val", "test"):
        print(
            f"  {s:5s}: good={len(splits[s]['good']):3d}, defects={len(splits[s]['defects']):2d}"
        )

    print("\nGénération de datasets/defect_seg ...")
    defect_stats = _prepare_defect_seg_dataset(splits, rng)

    product_stats = {}
    if not args.skip_product:
        print("Génération de datasets/product_det ...")
        product_stats = _prepare_product_det_dataset(splits, rng)

    manifest = {
        "defect_seg": defect_stats,
        "product_det": product_stats,
        "test_manifest": [
            {"file": f"real_good_{i:04d}.png", "source": str(p), "label": "good"}
            for i, p in enumerate(splits["test"]["good"])
        ]
        + [
            {
                "file": f"real_{d['class_name']}_{i:04d}.png",
                "source": str(d["image"]),
                "mask": str(d["mask"]),
                "label": d["class_name"],
            }
            for i, d in enumerate(splits["test"]["defects"])
        ],
    }
    (DEFECT_SEG_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Résumé ===")
    print("defect_seg:", json.dumps(defect_stats, indent=2))
    if product_stats:
        print("product_det:", json.dumps(product_stats, indent=2))


if __name__ == "__main__":
    main()
