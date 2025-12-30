import os
from typing import Callable, Dict, List

import numpy as np
import torch

from detectron2.config import CfgNode
from detectron2.data import DatasetCatalog
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import BitMasks


DATASET_NAME = "prov_plaque_train"


def register_plaque_coco_instances(
    name: str,
    metadata: Dict,
    json_file: str,
    image_root: str,
    force: bool = False,
) -> None:
    """
    Wrapper around DatasetCatalog registration with sanity checks.
    """
    if (name in DatasetCatalog.list()) and not force:
        return

    assert os.path.isfile(json_file), f"Missing annotation file: {json_file}"
    assert os.path.isdir(image_root), f"Missing image root: {image_root}"

    from detectron2.data.datasets import register_coco_instances

    register_coco_instances(name, metadata, json_file, image_root)


def _build_lsj_augmentations(crop_size: int) -> List[T.Augmentation]:
    return [
        T.ResizeScale(
            min_scale=0.5,
            max_scale=2.0,
            target_height=crop_size,
            target_width=crop_size,
        ),
        T.FixedSizeCrop(crop_size=(crop_size, crop_size)),
        T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
        T.RandomFlip(prob=0.5, horizontal=False, vertical=True),  
    ]
#line 47. change vertical to true for all real runs AFTER we establish the right protocol 
#(don't want this to be a confound when comparing 3 class vs. 4 class for instance)

def build_plaque_train_mapper(cfg: CfgNode) -> Callable:
    crop_size = cfg.INPUT.CROP.SIZE
    augmentations = _build_lsj_augmentations(crop_size)

    def mapper(dataset_dict: Dict) -> Dict:
        dataset_dict = dataset_dict.copy()
        image = utils.read_image(dataset_dict["file_name"], format=cfg.INPUT.FORMAT)
        utils.check_image_size(dataset_dict, image)

        aug_input = T.AugInput(image)
        transforms = T.AugmentationList(augmentations)(aug_input)
        image = aug_input.image

        annos = [
            utils.transform_instance_annotations(obj, transforms, image.shape[:2])
            for obj in dataset_dict.pop("annotations")
        ]
        instances = utils.annotations_to_instances(
            annos,
            image.shape[:2],
            mask_format="bitmask",
        )
        if instances.has("gt_masks"):
            instances = utils.filter_empty_instances(instances)
            instances.gt_masks = instances.gt_masks.tensor

        image = image.astype(np.float32)
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        pixel_mean = torch.tensor(cfg.MODEL.PIXEL_MEAN).view(3, 1, 1)
        pixel_std = torch.tensor(cfg.MODEL.PIXEL_STD).view(3, 1, 1)
        image = (image - pixel_mean) / pixel_std

        dataset_dict["image"] = image
        dataset_dict["instances"] = instances
        return dataset_dict

    return mapper


def build_plaque_test_mapper(cfg: CfgNode) -> Callable:
    def mapper(dataset_dict: Dict) -> Dict:
        dataset_dict = dataset_dict.copy()
        image = utils.read_image(dataset_dict["file_name"], format=cfg.INPUT.FORMAT)
        utils.check_image_size(dataset_dict, image)

        image = image.astype(np.float32)
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        pixel_mean = torch.tensor(cfg.MODEL.PIXEL_MEAN).view(3, 1, 1)
        pixel_std = torch.tensor(cfg.MODEL.PIXEL_STD).view(3, 1, 1)
        image = (image - pixel_mean) / pixel_std

        dataset_dict["image"] = image
        return dataset_dict

    return mapper
