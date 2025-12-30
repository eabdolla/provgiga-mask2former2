"""
Copy-paste augmentation for CAA instances.
Pastes CAA plaques onto training images to address class imbalance.
"""

import os
import random
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np
import torch
from detectron2.config import CfgNode
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import Instances, Boxes

CAA_CATEGORY_ID = 4


def extract_caa_instances(dataset_dicts: List[Dict], image_root: str) -> List[Dict]:
    """Extract all CAA instances (image crop + mask) from the dataset."""
    instances = []

    for d in dataset_dicts:
        caa_annos = [a for a in d.get("annotations", []) if a["category_id"] == CAA_CATEGORY_ID]
        if not caa_annos:
            continue

        img_path = os.path.join(image_root, d["file_name"])
        image = cv2.imread(img_path)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        for anno in caa_annos:
            if "segmentation" not in anno or not anno["segmentation"]:
                continue

            # Create mask from polygon
            mask = np.zeros((h, w), dtype=np.uint8)
            for seg in anno["segmentation"]:
                if len(seg) >= 6:
                    pts = np.array(seg).reshape(-1, 2).astype(np.int32)
                    cv2.fillPoly(mask, [pts], 1)

            if mask.sum() == 0:
                continue

            # Crop to bounding box
            ys, xs = np.where(mask > 0)
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1

            instances.append({
                "image": image[y1:y2, x1:x2].copy(),
                "mask": mask[y1:y2, x1:x2].copy(),
            })

    print(f"Extracted {len(instances)} CAA instances for copy-paste augmentation")
    return instances


def copy_paste_caa(
    image: np.ndarray,
    instances: Instances,
    caa_pool: List[Dict],
    paste_prob: float = 0.5,
    max_pastes: int = 3,
    scale_range: Tuple[float, float] = (0.5, 1.5),
) -> Tuple[np.ndarray, Instances]:
    """
    Paste CAA instances onto image, avoiding existing plaques.
    """
    if not caa_pool or random.random() > paste_prob:
        return image, instances

    h, w = image.shape[:2]
    image = image.copy()

    # Build occupancy mask from existing instances
    occupied = np.zeros((h, w), dtype=bool)
    if instances.has("gt_masks") and len(instances) > 0:
        for m in instances.gt_masks:
            occupied |= (m.numpy() if isinstance(m, torch.Tensor) else m).astype(bool)

    new_masks, new_boxes, new_classes = [], [], []

    for _ in range(random.randint(1, max_pastes)):
        src = random.choice(caa_pool)
        src_img, src_mask = src["image"].copy(), src["mask"].copy()

        # Random scale
        scale = random.uniform(*scale_range)
        new_h, new_w = int(src_mask.shape[0] * scale), int(src_mask.shape[1] * scale)

        if new_h < 5 or new_w < 5 or new_h >= h or new_w >= w:
            continue

        src_img = cv2.resize(src_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        src_mask = cv2.resize(src_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        # Find valid placement (no overlap)
        for _ in range(50):
            x, y = random.randint(0, w - new_w), random.randint(0, h - new_h)
            if not np.any(occupied[y:y+new_h, x:x+new_w] & (src_mask > 0)):
                break
        else:
            continue  # Couldn't find valid placement

        # Paste
        paste_region = src_mask > 0
        image[y:y+new_h, x:x+new_w][paste_region] = src_img[paste_region]

        # Update occupancy and store annotation
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[y:y+new_h, x:x+new_w] = src_mask
        occupied |= full_mask.astype(bool)

        new_masks.append(full_mask)
        new_boxes.append([x, y, x + new_w, y + new_h])
        new_classes.append(CAA_CATEGORY_ID)

    # Merge new instances with existing
    if new_masks:
        if instances.has("gt_masks") and len(instances) > 0:
            old_masks = np.stack([m.numpy() if isinstance(m, torch.Tensor) else m for m in instances.gt_masks])
            old_boxes = instances.gt_boxes.tensor.numpy()
            old_classes = instances.gt_classes.numpy()
        else:
            old_masks = np.zeros((0, h, w), dtype=np.uint8)
            old_boxes = np.zeros((0, 4), dtype=np.float32)
            old_classes = np.zeros((0,), dtype=np.int64)

        all_masks = np.concatenate([old_masks, np.stack(new_masks)])
        all_boxes = np.concatenate([old_boxes, np.array(new_boxes, dtype=np.float32)])
        all_classes = np.concatenate([old_classes, np.array(new_classes, dtype=np.int64)])

        instances = Instances((h, w))
        instances.gt_masks = torch.from_numpy(all_masks)
        instances.gt_boxes = Boxes(torch.from_numpy(all_boxes))
        instances.gt_classes = torch.from_numpy(all_classes)

    return image, instances


def build_copypaste_train_mapper(cfg: CfgNode, caa_pool: List[Dict]) -> Callable:
    """Build training mapper with CAA copy-paste augmentation."""
    crop_size = cfg.INPUT.CROP.SIZE
    augmentations = [
        T.ResizeScale(min_scale=0.5, max_scale=2.0, target_height=crop_size, target_width=crop_size),
        T.FixedSizeCrop(crop_size=(crop_size, crop_size)),
        T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
        T.RandomFlip(prob=0.5, horizontal=False, vertical=True),
    ]

    def mapper(dataset_dict: Dict) -> Dict:
        dataset_dict = dataset_dict.copy()
        image = utils.read_image(dataset_dict["file_name"], format=cfg.INPUT.FORMAT)
        utils.check_image_size(dataset_dict, image)

        # Apply geometric augmentations
        aug_input = T.AugInput(image)
        transforms = T.AugmentationList(augmentations)(aug_input)
        image = aug_input.image

        annos = [utils.transform_instance_annotations(obj, transforms, image.shape[:2])
                 for obj in dataset_dict.pop("annotations")]
        instances = utils.annotations_to_instances(annos, image.shape[:2], mask_format="bitmask")

        if instances.has("gt_masks"):
            instances = utils.filter_empty_instances(instances)
            instances.gt_masks = instances.gt_masks.tensor

        # Apply CAA copy-paste
        image, instances = copy_paste_caa(image, instances, caa_pool)

        # Normalize
        image = torch.from_numpy(np.ascontiguousarray(image.astype(np.float32).transpose(2, 0, 1)))
        image = (image - torch.tensor(cfg.MODEL.PIXEL_MEAN).view(3, 1, 1)) / torch.tensor(cfg.MODEL.PIXEL_STD).view(3, 1, 1)

        dataset_dict["image"] = image
        dataset_dict["instances"] = instances
        return dataset_dict

    return mapper
