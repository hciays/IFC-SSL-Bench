import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import yaml
from lightly.transforms.multi_view_transform import MultiViewTransform
from PIL.Image import Image
from torch import Tensor
from torch.nn import Module
from torchvision.transforms import v2 as T

from data_processing.normalization import PerImageNormalize


def _load_cfg() -> dict:
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yml")
    with open(path, "r") as f:
        return yaml.safe_load(f)["transform"]


def _blur_kernel(size: int) -> int:
    """Kernel at 10% of the crop width, as in SimCLR and DINO, forced odd.
    """
    k = int(0.1 * size)
    return k + 1 if k % 2 == 0 else k


def _build_view(
    normalize: Optional[Dict[str, Any]],
    bio_transf: Optional[Module],
    input_size: int,
    output_size: int,
    rrc_scale: Tuple[float, float],
    hf_prob: float,
    vf_prob: float,
    ra_degrees: float,
    ra_trans: Optional[Tuple[float, float]],
    ra_shear: Optional[Tuple[float, float]],
    gb_prob: float,
    gb_sigmas: Tuple[float, float],
    gn_prob: float,
    gn_sigma: float,
) -> T.Compose:
    """One view. Shared by every objective so the pipelines cannot drift."""
    steps: List[Module] = [
        T.ToImage(),
        T.ToDtype(torch.float32, scale=False),
        T.Resize((input_size, input_size), antialias=True),
    ]

    if bio_transf is not None:
        steps += [bio_transf]                       # logicle

    # --- normalise first, so that 0 == channel background -----------------
    steps += [T.Normalize(mean=normalize["mean"], std=normalize["std"])
              if normalize else PerImageNormalize()]

    # --- geometry, on normalised tensors ----------------------------------
    steps += [
        T.RandomResizedCrop(size=output_size, scale=rrc_scale, antialias=True),
        T.RandomHorizontalFlip(p=hf_prob),
        T.RandomVerticalFlip(p=vf_prob),
        T.RandomAffine(degrees=ra_degrees, translate=ra_trans, shear=ra_shear),
    ]

    # --- photometric. Built only when used: RandomApply constructs its child
    #     eagerly, so a disabled transform with placeholder arguments would
    #     still be instantiated.
    if gb_prob > 0:
        steps += [T.RandomApply(
            [T.GaussianBlur(kernel_size=_blur_kernel(output_size), sigma=gb_sigmas)],
            p=gb_prob)]
    if gn_prob > 0 and gn_sigma:
        # clip=False: the default clips to [0, 1], which is wrong after
        # normalisation. sigma is in standard deviations.
        steps += [T.RandomApply(
            [T.GaussianNoise(sigma=gn_sigma, clip=False)], p=gn_prob)]

    return T.Compose(steps)


# =========================================================================
#  Supervised / evaluation
# =========================================================================

class EvalTransform:
    """Preprocessing and augmentation for every supervised-objective stage.
    """

    RRC_SCALE = (0.7, 1.0)
    HFLIP_P = 0.5
    VFLIP_P = 0.5
    ROTATION_DEG = 15.0
    IMG_SIZE = 224

    def __init__(self, normalize, bio_transf, img_size: int = IMG_SIZE):
        self.img_size = int(img_size)

        head = [T.ToImage(),
                T.ToDtype(torch.float32, scale=False),
                T.Resize((self.img_size, self.img_size), antialias=True)]
        if bio_transf is not None:
            head += [bio_transf]

        norm = [T.Normalize(mean=normalize["mean"], std=normalize["std"])
                if normalize else PerImageNormalize()]

        geometry = [
            T.RandomResizedCrop(size=self.img_size, scale=self.RRC_SCALE, antialias=True),
            T.RandomHorizontalFlip(p=self.HFLIP_P),
            T.RandomVerticalFlip(p=self.VFLIP_P),
            T.RandomRotation(degrees=self.ROTATION_DEG),
        ]

        self.eval = T.Compose(head + norm)
        self.train = T.Compose(head + norm + geometry)
        self.val = self.eval
        self.test = self.eval
        self.transform = self.eval

    def __call__(self, image: Union[Tensor, Image]) -> Tensor:
        return self.eval(image)

    def get(self):
        return self.train, self.val, self.test

    def describe(self) -> str:
        return (f"{self.img_size}px, normalise then geometry: "
                f"RandomResizedCrop{self.RRC_SCALE}, HFlip(p={self.HFLIP_P}), "
                f"VFlip(p={self.VFLIP_P}), Rotation(±{self.ROTATION_DEG:g}°)")


# =========================================================================
#  Self-supervised
# =========================================================================

class SSLView:
    """A single self-supervised view."""

    def __init__(self, normalize, bio_transf, output_size: int,
                 rrc_scale: Tuple[float, float], gb_prob: float,
                 gn_prob: float = 0.0, cfg: Optional[dict] = None):
        cfg = cfg or _load_cfg()
        self.transform = _build_view(
            normalize=normalize,
            bio_transf=bio_transf,
            input_size=cfg["global_size"],
            output_size=output_size,
            rrc_scale=tuple(rrc_scale),
            hf_prob=cfg["hf_prob"],
            vf_prob=cfg["vf_prob"],
            ra_degrees=cfg["ra_degrees"],
            ra_trans=tuple(cfg["ra_trans"]),
            ra_shear=tuple(cfg["ra_shear"]),
            gb_prob=gb_prob,
            gb_sigmas=tuple(cfg["gb_sigmas"]),
            gn_prob=gn_prob,
            gn_sigma=cfg["gn_sigma"],
        )

    def __call__(self, image: Union[Tensor, Image]) -> Tensor:
        return self.transform(image)


class TwoViewTransform(MultiViewTransform):
    """Two views.
    """

    def __init__(self, normalize=None, bio_transf=None, asymmetric: bool = False):
        cfg = _load_cfg()
        probs = (tuple(cfg["gb_prob_asymmetric"]) if asymmetric
                 else (cfg["gb_prob_symmetric"], cfg["gb_prob_symmetric"]))
        self.transforms = [
            SSLView(normalize, bio_transf, cfg["global_size"],
                    cfg["rrc_scale"], gb_prob=p,
                    gn_prob=cfg["gn_prob"], cfg=cfg)
            for p in probs
        ]
        super().__init__(transforms=self.transforms)


class DINOTransforms(MultiViewTransform):
    """Multi-crop for DINO and DINOv2.
    """

    def __init__(self, normalize=None, bio_transf=None, dinov2: bool = False):
        cfg = _load_cfg()
        g_scale = cfg["dinov2_global_rrc_scale"] if dinov2 else cfg["global_rrc_scale"]
        l_scale = cfg["dinov2_local_rrc_scale"] if dinov2 else cfg["local_rrc_scale"]
        gb0, gb1, gb_local = cfg["gb_prob_dino"]

        self.global_transform_0 = SSLView(
            normalize, bio_transf, cfg["global_size"], g_scale,
            gb_prob=gb0, gn_prob=cfg["gn_prob"], cfg=cfg)
        self.global_transform_1 = SSLView(
            normalize, bio_transf, cfg["global_size"], g_scale,
            gb_prob=gb1, gn_prob=cfg["gn_prob"], cfg=cfg)
        self.local_transform = SSLView(
            normalize, bio_transf, cfg["local_size"], l_scale,
            gb_prob=gb_local, gn_prob=cfg["gn_prob"], cfg=cfg)

        self.transforms = ([self.global_transform_0, self.global_transform_1]
                           + [self.local_transform] * cfg["local_views"])
        super().__init__(self.transforms)