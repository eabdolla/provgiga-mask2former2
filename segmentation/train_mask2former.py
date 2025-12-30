import argparse
import json
import logging
import math
import os
from typing import List, Tuple

import torch
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.engine import DefaultTrainer, hooks, launch
from detectron2.evaluation import COCOEvaluator
from detectron2.utils.logger import setup_logger
from mask2former.config import add_maskformer2_config

from segmentation.config import add_prov_gigapath_config
from segmentation.data import build_plaque_test_mapper, build_plaque_train_mapper
from segmentation.data import extract_caa_instances, build_copypaste_train_mapper
import segmentation.modeling  # noqa: F401  # ensure backbone registration

# Global state for copy-paste augmentation
_caa_pool = None
_copy_paste_enabled = False


def split_annotations_by_slides(
    annotations_path: str,
    val_slides: List[str],
) -> Tuple[dict, dict]:
    logger = logging.getLogger(__name__)
    with open(annotations_path, "r") as f:
        coco = json.load(f)

    val_slide_set = set(val_slides)
    train_images, val_images = [], []
    for img in coco["images"]:
        if img.get("slide_name") in val_slide_set:
            val_images.append(img)
        else:
            train_images.append(img)

    image_id_to_split = {img["id"]: "train" for img in train_images}
    image_id_to_split.update({img["id"]: "val" for img in val_images})

    train_annotations, val_annotations = [], []
    for anno in coco["annotations"]:
        split = image_id_to_split.get(anno["image_id"], "train")
        if split == "train":
            train_annotations.append(anno)
        else:
            val_annotations.append(anno)

    base = {k: v for k, v in coco.items() if k not in ["images", "annotations"]}
    train_coco = {**base, "images": train_images, "annotations": train_annotations}
    val_coco = {**base, "images": val_images, "annotations": val_annotations}
    logger.info(
        "Slide split -> train: %d images / %d annos, val: %d images / %d annos",
        len(train_images),
        len(train_annotations),
        len(val_images),
        len(val_annotations),
    )
    return train_coco, val_coco


def save_coco(annotations: dict, path: str) -> None:
    if 'info' not in annotations:
        annotations['info'] = {'description': 'Amyloid plaque dataset', 'version': '1.0', 'year': 2025}
    with open(path, "w") as f:
        json.dump(annotations, f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train Mask2Former with Prov-GigaPath backbone")
    parser.add_argument("--config-file", default="", help="Path to config yaml")
    parser.add_argument("--annotations", required=True, help="COCO annotation file")
    parser.add_argument("--images-root", required=True, help="Directory with plaque patches")
    parser.add_argument(
        "--val-slides",
        required=True,
        help="Text file listing slide names (one per line) to reserve for validation",
    )
    parser.add_argument("--output", required=True, help="Directory for logs and checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-paste", action="store_true", help="Enable CAA copy-paste augmentation")
    parser.add_argument("--opts", default=[], nargs=argparse.REMAINDER)
    return parser.parse_args()


class ProvMask2FormerTrainer(DefaultTrainer):
    @classmethod
    def build_optimizer(cls, cfg, model):
        params = []
        memo = set()
        for module_name, module in model.named_modules():
            for param in module.parameters(recurse=False):
                if not param.requires_grad or param in memo:
                    continue
                memo.add(param)
                lr = cfg.SOLVER.BASE_LR
                if "backbone" in module_name:
                    lr *= cfg.SOLVER.BACKBONE_MULTIPLIER
                params.append({"params": [param], "lr": lr})
        return torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)

    @classmethod
    def build_train_loader(cls, cfg):
        global _caa_pool, _copy_paste_enabled
        if _copy_paste_enabled and _caa_pool is not None:
            mapper = build_copypaste_train_mapper(cfg, _caa_pool)
        else:
            mapper = build_plaque_train_mapper(cfg)
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        mapper = build_plaque_test_mapper(cfg)
        return build_detection_test_loader(cfg, dataset_name, mapper=mapper)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(dataset_name, cfg, False, output_folder)

#commented out below code to prevent the best_model.pth from being created which seems to have been causing issues.
    # def build_hooks(self):
    #     hooks_list = super().build_hooks()
    #     best_checkpoint = hooks.BestCheckpointer(
    #         self.cfg.TEST.EVAL_PERIOD,
    #         DetectionCheckpointer(self.model, self.cfg.OUTPUT_DIR),
    #         "segm/AP",
    #         mode="max",
    #     )
    #     for idx, hook in enumerate(hooks_list):
    #         if isinstance(hook, hooks.EvalHook):
    #             hooks_list.insert(idx + 1, best_checkpoint)
    #             break
    #     else:
    #         hooks_list.append(best_checkpoint)
    #     return hooks_list


def setup_cfg(args: argparse.Namespace, train_json: str, val_json: str) -> get_cfg:
    cfg = get_cfg()
    add_maskformer2_config(cfg)
    add_prov_gigapath_config(cfg)
    if args.config_file:
        cfg.merge_from_file(args.config_file)
    if args.opts:
        cfg.merge_from_list(args.opts)

    cfg.DATASETS.TRAIN = ("plaque_train",)
    cfg.DATASETS.TEST = ("plaque_val",)
    cfg.INPUT.FORMAT = "RGB"
    cfg.INPUT.CROP.SIZE = 512
    cfg.INPUT.SIZE_DIVISIBILITY = 32
    cfg.INPUT.TEST_MAX_SIZE = 2048
    cfg.DATALOADER.SAMPLER_TRAIN = "RepeatFactorTrainingSampler"
    cfg.DATALOADER.REPEAT_THRESHOLD = 0.08 #oversamples patches which include underrepresented classes (CAA and large diffuse)

    cfg.MODEL.META_ARCHITECTURE = "MaskFormer"
    cfg.MODEL.BACKBONE.NAME = "build_prov_vit_adapter_backbone"
    cfg.MODEL.PROV_GIGAPATH.MODEL_NAME = "hf_hub:prov-gigapath/prov-gigapath"
    cfg.MODEL.PROV_GIGAPATH.OUT_CHANNELS = 256
    cfg.MODEL.SEM_SEG_HEAD.NAME = "MaskFormerHead"
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 3 #if you want large diffuse included, change this line to 4 and run with precollapse
    cfg.MODEL.SEM_SEG_HEAD.PIXEL_DECODER_NAME = "MSDeformAttnPixelDecoder"
    cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = ["res2", "res3", "res4", "res5"]
    cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES = ["res3", "res4", "res5"]
    cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE = 4
    cfg.MODEL.PIXEL_MEAN = [123.675, 116.28, 103.53]
    cfg.MODEL.PIXEL_STD = [58.395, 57.12, 57.375]
    cfg.MODEL.WEIGHTS = ""
    cfg.MODEL.MASK_FORMER.TRANSFORMER_DECODER_NAME = "MultiScaleMaskedTransformerDecoder"
    cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE = "multi_scale_pixel_decoder"
    cfg.MODEL.MASK_FORMER.DEEP_SUPERVISION = True
    cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES = 100
    cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = True

    cfg.SOLVER.IMS_PER_BATCH = args.batch_size
    cfg.SOLVER.BASE_LR = 1e-4
    cfg.SOLVER.WEIGHT_DECAY = 0.05
    cfg.SOLVER.BACKBONE_MULTIPLIER = 0.1

    cfg.TEST.EVAL_PERIOD = 0  # filled after dataset stats
    cfg.OUTPUT_DIR = args.output
    cfg.SEED = args.seed

    cfg.freeze()
    return cfg


def main(args):
    global _caa_pool, _copy_paste_enabled

    setup_logger()
    os.makedirs(args.output, exist_ok=True)

    with open(args.val_slides, "r") as f:
        val_slides = [line.strip() for line in f if line.strip()]

    train_coco, val_coco = split_annotations_by_slides(args.annotations, val_slides)
    train_json = os.path.join(args.output, "train_annotations.json")
    val_json = os.path.join(args.output, "val_annotations.json")
    save_coco(train_coco, train_json)
    save_coco(val_coco, val_json)

    register_coco_instances("plaque_train", {}, train_json, args.images_root)
    register_coco_instances("plaque_val", {}, val_json, args.images_root)

    # Setup copy-paste augmentation if enabled
    _copy_paste_enabled = getattr(args, 'copy_paste', False)
    if _copy_paste_enabled:
        train_dataset_dicts = DatasetCatalog.get("plaque_train")
        _caa_pool = extract_caa_instances(train_dataset_dicts, args.images_root)
        print(f"Copy-paste augmentation ENABLED with {len(_caa_pool)} CAA instances")
    else:
        print("Copy-paste augmentation DISABLED")

    cfg = setup_cfg(args, train_json, val_json).clone()

    train_dataset_dicts = DatasetCatalog.get("plaque_train")
    num_images = len(train_dataset_dicts)
    iters_per_epoch = max(1, math.ceil(num_images / cfg.SOLVER.IMS_PER_BATCH))
    max_iter = iters_per_epoch * args.epochs

    cfg.defrost()
    cfg.SOLVER.MAX_ITER = max_iter
    cfg.SOLVER.STEPS = [int(0.9 * max_iter), int(0.95 * max_iter)]
    cfg.SOLVER.WARMUP_ITERS = 0
    cfg.SOLVER.CHECKPOINT_PERIOD = iters_per_epoch * 5
    cfg.TEST.EVAL_PERIOD = iters_per_epoch * 5
    cfg.freeze()

    config_path = os.path.join(cfg.OUTPUT_DIR, "config.yaml")
    with open(config_path, "w") as f:
        f.write(cfg.dump())

    trainer = ProvMask2FormerTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    args = parse_args()
    launch(
        main,
        args.num_gpus,
        args=(args,),
        dist_url="auto",
    )
