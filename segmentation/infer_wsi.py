import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
import torch
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger
from mask2former.config import add_maskformer2_config
from openslide import OpenSlide

from segmentation.config import add_prov_gigapath_config
import segmentation.modeling  # noqa: F401  # ensure backbone registration


@dataclass
class Tile:
    x: int
    y: int
    image: np.ndarray


def tile_slide(slide: OpenSlide, tile_size: int, overlap: int) -> Iterable[Tile]:
    width, height = slide.dimensions
    stride = tile_size - overlap
    stride = max(1, stride)
    max_left = max(width - tile_size, 0)
    max_top = max(height - tile_size, 0)

    for top in range(0, height, stride):
        for left in range(0, width, stride):
            clamped_left = min(left, max_left)
            clamped_top = min(top, max_top)
            region = slide.read_region((clamped_left, clamped_top), 0, (tile_size, tile_size)).convert("RGB")
            yield Tile(clamped_left, clamped_top, np.array(region))
        if top >= max_top:
            break


def build_predictor(config_path: str, weights: str) -> DefaultPredictor:
    cfg = get_cfg()
    add_maskformer2_config(cfg)
    add_prov_gigapath_config(cfg)
    cfg.merge_from_file(config_path)
    cfg.MODEL.WEIGHTS = weights
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.INPUT.FORMAT = "RGB"
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 3
    cfg.freeze()
    return DefaultPredictor(cfg)


def mask_area_threshold(pixels_per_micron: float, min_area_um2: float) -> float:
    return min_area_um2 * (pixels_per_micron ** 2)


def mask_iou(det_a: Dict, det_b: Dict) -> float:
    ax, ay, aw, ah = det_a["bbox"]
    bx, by, bw, bh = det_b["bbox"]

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0

    a_mask = det_a["_mask"]
    b_mask = det_b["_mask"]

    a_slice = a_mask[iy1 - ay : iy2 - ay, ix1 - ax : ix2 - ax]
    b_slice = b_mask[iy1 - by : iy2 - by, ix1 - bx : ix2 - bx]

    intersection = np.logical_and(a_slice, b_slice).sum()
    if intersection == 0:
        return 0.0

    union = a_mask.sum() + b_mask.sum() - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def run_inference_on_slide(
    predictor: DefaultPredictor,
    slide_path: str,
    tile_size: int,
    overlap: int,
    min_area_px: float,
    iou_threshold: float,
) -> Tuple[List[Dict], int, int]:
    slide = OpenSlide(slide_path)
    slide_w, slide_h = slide.dimensions
    slide_results = []

    for tile in tile_slide(slide, tile_size, overlap):
        image = tile.image
        h, w = image.shape[:2]

        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)

        image = image[:, :, ::-1]  # RGB -> BGR so DefaultPredictor hands RGB to the model
        outputs = predictor(image)
        instances = outputs["instances"].to("cpu")
        masks = instances.pred_masks.numpy()
        scores = instances.scores.numpy()
        classes = instances.pred_classes.numpy()

        if pad_h > 0 or pad_w > 0:
            masks = masks[:, :h, :w]

        for mask, score, clazz in zip(masks, scores, classes):
            area = mask.sum()
            if area < min_area_px:
                continue
            y_indices, x_indices = np.where(mask)
            if len(x_indices) == 0:
                continue
            y0_local, y1_local = y_indices.min(), y_indices.max() + 1
            x0_local, x1_local = x_indices.min(), x_indices.max() + 1
            x_min = int(x0_local + tile.x)
            y_min = int(y0_local + tile.y)
            x_max = int(x1_local + tile.x - 1)
            y_max = int(y1_local + tile.y - 1)
            bbox = [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1]
            local_mask = mask[y0_local:y1_local, x0_local:x1_local]
            contours, _ = cv2.findContours((local_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            segmentation = []
            for contour in contours:
                if contour.shape[0] < 3:
                    continue
                contour = contour.squeeze(1)
                contour[:, 0] += x_min
                contour[:, 1] += y_min
                segmentation.append(contour.flatten().astype(float).tolist())
            if not segmentation:
                continue
            category_id = {0: 1, 1: 2, 2: 4}.get(int(clazz))
            if category_id is None:
                continue
            slide_results.append(
                {
                    "score": float(score),
                    "category_id": category_id,
                    "bbox": bbox,
                    "segmentation": segmentation,
                    "tile_x": tile.x,
                    "tile_y": tile.y,
                    "offset_x": int(x_min),
                    "offset_y": int(y_min),
                    "_mask": local_mask.astype(bool),
                }
            )

    slide.close()
    slide_results.sort(key=lambda x: x["score"], reverse=True)
    kept: List[Dict] = []
    for det in slide_results:
        if not kept:
            kept.append(det)
            continue
        if all(mask_iou(det, prev) < iou_threshold for prev in kept):
            kept.append(det)

    for det in kept:
        det.pop("_mask", None)

    return kept, slide_w, slide_h


def main():
    parser = argparse.ArgumentParser("WSI inference for Prov-GigaPath Mask2Former")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--slides-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--mpp", type=float, required=True, help="Microns per pixel at level 0")
    parser.add_argument("--min-area-um2", type=float, default=500.0)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()

    setup_logger()

    predictor = build_predictor(args.config, args.weights)
    min_area_px = mask_area_threshold(1.0 / args.mpp, args.min_area_um2)

    detections = []
    images_meta = []
    for slide_name in sorted(os.listdir(args.slides_dir)):
        slide_path = os.path.join(args.slides_dir, slide_name)
        if not slide_name.lower().endswith((".svs", ".tif", ".tiff")):
            continue
        slide_preds, slide_w, slide_h = run_inference_on_slide(
            predictor,
            slide_path,
            args.tile_size,
            args.overlap,
            min_area_px,
            args.iou_threshold,
        )
        image_id = len(images_meta) + 1
        images_meta.append(
            {
                "id": image_id,
                "file_name": slide_name,
                "width": slide_w,
                "height": slide_h,
            }
        )
        for det in slide_preds:
            det["slide"] = slide_name
            det["image_id"] = image_id
        detections.extend(slide_preds)

    output = {
        "images": images_meta,
        "annotations": detections,
    }

    with open(args.output_json, "w") as f:
        json.dump(output, f)


if __name__ == "__main__":
    main()
