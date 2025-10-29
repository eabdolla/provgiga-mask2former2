from detectron2.config import CfgNode as CN


def add_prov_gigapath_config(cfg):
    """
    Extend Detectron2/Mask2Former configs with Prov-GigaPath specific options.
    """
    cfg.MODEL.PROV_GIGAPATH = CN()
    cfg.MODEL.PROV_GIGAPATH.MODEL_NAME = "hf_hub:prov-gigapath/prov-gigapath"
    cfg.MODEL.PROV_GIGAPATH.WEIGHTS = ""
    cfg.MODEL.PROV_GIGAPATH.OUT_CHANNELS = 256
