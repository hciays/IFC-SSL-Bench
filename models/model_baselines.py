import copy
import math
from typing import List, Optional, Tuple

import timm
import torch
from lightning import LightningModule
from lightly.loss import (
    BarlowTwinsLoss,
    DINOLoss,
    IBOTPatchLoss,
    KoLeoLoss,
    NegativeCosineSimilarity,
    NTXentLoss,
    VICRegLoss,
)
from lightly.models import utils
from lightly.models.modules import (
    DINOv2ProjectionHead,
    MaskedVisionTransformerTIMM,
    heads,
)
from lightly.models.utils import random_block_mask, update_drop_path_rate
from lightly.utils.scheduler import cosine_schedule, linear_warmup_schedule
from torch import distributed, nn
from torch.nn import functional as F

from models.model_utils import build_optimizer, build_param_groups, build_scheduler

BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


def has_batchnorm(module: nn.Module) -> bool:
    return any(isinstance(m, BN_TYPES) for m in module.modules())


@torch.no_grad()
def sync_buffers(online: nn.Module, momentum: nn.Module) -> None:
    """Copy running statistics from an online module to its momentum copy."""
    for b_online, b_momentum in zip(online.buffers(), momentum.buffers()):
        b_momentum.copy_(b_online)


# =========================================================================
#  Base
# =========================================================================

class _SSLBase(LightningModule):
    """Shared machinery. Subclasses set OPTIM_NAME, build their modules and
    implement `_heads()`, optionally `_momentum_pairs()`, and `_loss(views)`.
    """

    OPTIM_NAME: str = "ssl"
    USES_MOMENTUM: bool = False

    def __init__(self, backbone: nn.Module, h_params: dict, freeze: bool = False):
        super().__init__()
        self._uses_bn = has_batchnorm(backbone)
        i = 0 if self._uses_bn else 1          # config pairs: [batchnorm, layernorm]

        self.h_params = h_params
        self.max_epochs: int = h_params["max_epochs"]
        self.lr: float = h_params["lr"][i]
        self.weight_decay: float = h_params["weight_decay"][i]
        if "momentum" in h_params:
            self.base_momentum: float = h_params["momentum"][i]

        self.backbone = backbone
        self.feat_dim: int = backbone.feat_dim

        self.freeze_encoder = freeze
        if self.freeze_encoder:
            self.backbone.freeze()

        self.train_losses: List[float] = []
        self.train_loss_epoch: List[float] = []
        self._epoch_loss_sum = 0.0
        self._epoch_loss_count = 0

    # ---- hooks ------------------------------------------------------------

    def _heads(self) -> List[nn.Module]:
        raise NotImplementedError

    def _momentum_pairs(self) -> List[Tuple[nn.Module, nn.Module]]:
        return []

    def _loss(self, views: List[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    # ---- shared -----------------------------------------------------------

    @staticmethod
    def _unpack(batch):
        return batch["image"] if isinstance(batch, dict) else batch[0]

    def configure_model(self):
        if self._uses_bn and distributed.is_available() and distributed.is_initialized():
            self.backbone = nn.SyncBatchNorm.convert_sync_batchnorm(self.backbone)
            for head in self._heads():
                nn.SyncBatchNorm.convert_sync_batchnorm(head)

    def momentum_value(self) -> float:
        """base_momentum -> 1.0 on a cosine schedule. Overridden by MoCo v2."""
        total = max(1, self.trainer.estimated_stepping_batches)
        cos = (1 + math.cos(math.pi * self.global_step / total)) / 2
        return 1.0 - (1.0 - self.base_momentum) * cos

    def _update_momentum(self) -> None:
        m = self.momentum_value()
        for online, momentum in self._momentum_pairs():
            utils.update_momentum(online, momentum, m=m)
            sync_buffers(online, momentum)

    def training_step(self, batch, _=0):
        if self.USES_MOMENTUM:
            self._update_momentum()

        loss = self._loss(self._unpack(batch))
        self.log("train_loss", loss, on_step=True, on_epoch=True,
                 prog_bar=True, logger=True, sync_dist=True)

        self._epoch_loss_sum += float(loss.detach())
        self._epoch_loss_count += 1
        return loss

    def on_train_epoch_end(self):
        if self._epoch_loss_count:
            mean_loss = self._epoch_loss_sum / self._epoch_loss_count
            self.train_loss_epoch.append(mean_loss)
            print(f"Epoch {self.current_epoch + 1}/{self.trainer.max_epochs} "
                  f"| loss = {mean_loss:.4f}")
        self._epoch_loss_sum = 0.0
        self._epoch_loss_count = 0

    def configure_optimizers(self):
        params = build_param_groups(
            backbone=self.backbone, heads=self._heads(),
            lr=self.lr, wd=self.weight_decay,
        )
        optim = build_optimizer(self.OPTIM_NAME, self._uses_bn, params,
                                self.lr, self.weight_decay)
        return {"optimizer": optim,
                "lr_scheduler": build_scheduler(self.trainer, optim)}

    @torch.no_grad()
    def get_embeddings(self, batch: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(batch)
        return feats.flatten(start_dim=1) if feats.ndim > 2 else feats



class SimCLR(_SSLBase):
    OPTIM_NAME = "simclr"
    PROJ_HIDDEN = 2048
    EMB_DIM = 128

    def __init__(self, backbone, h_params, freeze=False):
        super().__init__(backbone, h_params, freeze)
        self.projection_head = heads.SimCLRProjectionHead(
            self.feat_dim, self.PROJ_HIDDEN, self.EMB_DIM,
            num_layers=2, batch_norm=True)
        self.loss_function = NTXentLoss(temperature=h_params["temperature"],
                                        gather_distributed=True)

    def _heads(self):
        return [self.projection_head]

    def forward(self, x):
        return F.normalize(self.projection_head(self.backbone(x)), dim=1)

    def _loss(self, views):
        return self.loss_function(self.forward(views[0]), self.forward(views[1]))




class MoCoV2(_SSLBase):
    OPTIM_NAME = "mocov2"
    USES_MOMENTUM = True
    PROJ_HIDDEN = 2048   
    EMB_DIM = 128

    def __init__(self, backbone, h_params, freeze=False):
        super().__init__(backbone, h_params, freeze)
        self.projection_head = heads.MoCoProjectionHead(
            self.feat_dim, self.PROJ_HIDDEN, self.EMB_DIM,
            num_layers=2, batch_norm=False)

        self.backbone_momentum = copy.deepcopy(self.backbone)
        self.projection_head_momentum = copy.deepcopy(self.projection_head)
        for m in (self.backbone_momentum, self.projection_head_momentum):
            utils.deactivate_requires_grad(m)
            m.eval()

        self.loss_function = NTXentLoss(
            temperature=h_params["temperature"],
            memory_bank_size=(h_params["memory_bank"], self.EMB_DIM),
            gather_distributed=True,
        )

    def _heads(self):
        return [self.projection_head]

    def _momentum_pairs(self):
        return [(self.backbone, self.backbone_momentum),
                (self.projection_head, self.projection_head_momentum)]

    def momentum_value(self) -> float:
        return self.base_momentum

    def forward(self, x):
        return F.normalize(self.projection_head(self.backbone(x)), dim=1)

    @torch.no_grad()
    def forward_momentum(self, x):
        feats = self.backbone_momentum(x)
        return F.normalize(self.projection_head_momentum(feats), dim=1).detach()

    def _loss(self, views):
        img_q, img_k = views[0], views[1]
        if self._uses_bn:
            img_k, shuffle = utils.batch_shuffle(img_k)
        q = self.forward(img_q)
        k = self.forward_momentum(img_k)
        if self._uses_bn:
            k = utils.batch_unshuffle(k, shuffle)
        return self.loss_function(q, k)



class MoCoV3(_SSLBase):
    OPTIM_NAME = "mocov3"
    USES_MOMENTUM = True
    PROJ_HIDDEN = 4096        
    PRED_HIDDEN = 4096        
    EMB_DIM = 256

    def __init__(self, backbone, h_params, freeze=False):
        super().__init__(backbone, h_params, freeze)
        self.projection_head = heads.MoCoProjectionHead(
            self.feat_dim, self.PROJ_HIDDEN, self.EMB_DIM,
            num_layers=3, batch_norm=True)
        self.predictor = nn.Sequential(
            nn.Linear(self.EMB_DIM, self.PRED_HIDDEN, bias=False),
            nn.BatchNorm1d(self.PRED_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Linear(self.PRED_HIDDEN, self.EMB_DIM, bias=True),
        )

        self.backbone_momentum = copy.deepcopy(self.backbone)
        self.projection_head_momentum = copy.deepcopy(self.projection_head)
        for m in (self.backbone_momentum, self.projection_head_momentum):
            utils.deactivate_requires_grad(m)
            m.eval()
        self.loss_function = NTXentLoss(temperature=h_params["temperature"],
                                        gather_distributed=True)

    def _heads(self):
        return [self.projection_head, self.predictor]

    def _momentum_pairs(self):
        return [(self.backbone, self.backbone_momentum),
                (self.projection_head, self.projection_head_momentum)]

    def forward(self, x):
        z = self.predictor(self.projection_head(self.backbone(x)))
        return F.normalize(z, dim=1)

    @torch.no_grad()
    def forward_momentum(self, x):
        feats = self.backbone_momentum(x)
        return F.normalize(self.projection_head_momentum(feats), dim=1).detach()

    def _loss(self, views):
        l0 = self.loss_function(self.forward(views[0]), self.forward_momentum(views[1]))
        l1 = self.loss_function(self.forward(views[1]), self.forward_momentum(views[0]))
        return 0.5 * (l0 + l1)
    

class BYOL(_SSLBase):
    OPTIM_NAME = "byol"
    USES_MOMENTUM = True
    PROJ_HIDDEN = 4096       
    EMB_DIM = 256            
    PRED_HIDDEN = 4096       

    def __init__(self, backbone, h_params, freeze=False):
        super().__init__(backbone, h_params, freeze)
        self.projection_head = heads.BYOLProjectionHead(
            self.feat_dim, self.PROJ_HIDDEN, self.EMB_DIM)
        self.prediction_head = heads.BYOLPredictionHead(
            self.EMB_DIM, self.PRED_HIDDEN, self.EMB_DIM)

        self.backbone_momentum = copy.deepcopy(self.backbone)
        self.projection_head_momentum = copy.deepcopy(self.projection_head)
        for m in (self.backbone_momentum, self.projection_head_momentum):
            utils.deactivate_requires_grad(m)
            m.eval()

        self.loss_function = NegativeCosineSimilarity()

    def _heads(self):
        return [self.projection_head, self.prediction_head]

    def _momentum_pairs(self):
        return [(self.backbone, self.backbone_momentum),
                (self.projection_head, self.projection_head_momentum)]

    def forward(self, x):
        z = self.prediction_head(self.projection_head(self.backbone(x)))
        return F.normalize(z, dim=1)

    @torch.no_grad()
    def forward_momentum(self, x):
        feats = self.backbone_momentum(x)
        return F.normalize(self.projection_head_momentum(feats), dim=1).detach()

    def _loss(self, views):
        p0, p1 = self.forward(views[0]), self.forward(views[1])
        z0, z1 = self.forward_momentum(views[0]), self.forward_momentum(views[1])
        return 0.5 * (self.loss_function(p0, z1) + self.loss_function(p1, z0))



class BarlowTwins(_SSLBase):
    OPTIM_NAME = "barlowtwins"
    PROJ_DIM = 2048
    LAMBDA = 5.1e-3          

    def __init__(self, backbone, h_params, freeze=False):
        super().__init__(backbone, h_params, freeze)
        self.projection_head = heads.BarlowTwinsProjectionHead(
            self.feat_dim, self.PROJ_DIM, self.PROJ_DIM)
        self.loss_function = BarlowTwinsLoss(lambda_param=self.LAMBDA,
                                             gather_distributed=True)

    def _heads(self):
        return [self.projection_head]

    def forward(self, x):
        return self.projection_head(self.backbone(x))      # not normalised

    def _loss(self, views):
        return self.loss_function(self.forward(views[0]), self.forward(views[1]))



class VICReg(_SSLBase):
    OPTIM_NAME = "vicreg"
    PROJ_DIM = 2048           
    LAMBDA = 25.0            
    MU = 25.0                 
    NU = 1.0                  

    def __init__(self, backbone, h_params, freeze=False):
        super().__init__(backbone, h_params, freeze)
        self.projection_head = heads.VICRegProjectionHead(
            input_dim=self.feat_dim, hidden_dim=self.PROJ_DIM,
            output_dim=self.PROJ_DIM, num_layers=3)
        self.loss_function = VICRegLoss(
            lambda_param=self.LAMBDA, mu_param=self.MU, nu_param=self.NU,
            gather_distributed=True)

    def _heads(self):
        return [self.projection_head]

    def forward(self, x):
        return self.projection_head(self.backbone(x))

    def _loss(self, views):
        return self.loss_function(self.forward(views[0]), self.forward(views[1]))



class DINO(_SSLBase):
    OPTIM_NAME = "dino"
    USES_MOMENTUM = True
    PROJ_HIDDEN = 2048        
    BOTTLENECK = 256          
    OUTPUT_DIM = 65536        
    N_GLOBAL_VIEWS = 2
    WARMUP_TEACHER_TEMP = 0.04
    TEACHER_TEMP = 0.04
    STUDENT_TEMP = 0.1
    WARMUP_TEACHER_TEMP_EPOCHS = 30
    WD_SCHEDULE = (0.04, 0.4)

    def __init__(self, backbone, h_params, freeze=False):
        super().__init__(backbone, h_params, freeze)
        self.n_global = h_params.get("n_global_views", self.N_GLOBAL_VIEWS)

        def make_head():
            return heads.DINOProjectionHead(
                self.feat_dim, self.PROJ_HIDDEN, self.BOTTLENECK, self.OUTPUT_DIM,
                batch_norm=self._uses_bn,
                freeze_last_layer=1,   
                norm_last_layer=True,
            )

        self.projection_head = make_head()
        self.teacher_backbone = copy.deepcopy(self.backbone)
        self.teacher_head = make_head()
        self.teacher_head.load_state_dict(self.projection_head.state_dict())
        for m in (self.teacher_backbone, self.teacher_head):
            utils.deactivate_requires_grad(m)
            m.eval()

        self.loss_function = DINOLoss(
            output_dim=self.OUTPUT_DIM,
            warmup_teacher_temp=self.WARMUP_TEACHER_TEMP,
            teacher_temp=self.TEACHER_TEMP,
            warmup_teacher_temp_epochs=min(self.WARMUP_TEACHER_TEMP_EPOCHS,
                                           max(1, self.max_epochs // 3)),
            student_temp=self.STUDENT_TEMP,
        )

    def _heads(self):
        return [self.projection_head]

    def _momentum_pairs(self):
        return [(self.backbone, self.teacher_backbone),
                (self.projection_head, self.teacher_head)]

    def forward(self, x):
        return self.projection_head(self.backbone(x))

    @torch.no_grad()
    def forward_teacher(self, x):
        return self.teacher_head(self.teacher_backbone(x))

    def _loss(self, views):
        teacher_out = [self.forward_teacher(v) for v in views[:self.n_global]]
        student_out = [self.forward(v) for v in views]
        return self.loss_function(teacher_out, student_out, epoch=self.current_epoch)

    def on_after_backward(self):
        self.projection_head.cancel_last_layer_gradients(self.current_epoch)

    def on_before_optimizer_step(self, optimizer, *args):
        wd = cosine_schedule(step=self.global_step,
                             max_steps=self.trainer.estimated_stepping_batches,
                             start_value=self.WD_SCHEDULE[0],
                             end_value=self.WD_SCHEDULE[1])
        for group in optimizer.param_groups:
            if group.get("weight_decay", 0.0) != 0.0:
                group["weight_decay"] = wd



class _DINOv2Head(nn.Module):
    def __init__(self, dino_head, ibot_head):
        super().__init__()
        self.dino_head = dino_head
        self.ibot_head = ibot_head


class DINOv2(_SSLBase):
    OPTIM_NAME = "dinov2"
    USES_MOMENTUM = False
    VIT_NAME = "vit_small_patch16_224"
    PROJ_HIDDEN = 2048
    BOTTLENECK = 256
    OUTPUT_DIM = 65536
    N_GLOBAL_VIEWS = 2
    KOLEO_WEIGHT = 0.1
    IBOT_SEPARATE_HEAD = False
    DROP_PATH_RATE = 0.1
    WD_SCHEDULE = (0.04, 0.4)

    def __init__(self, backbone, h_params, freeze=False):
        super().__init__(backbone, h_params, freeze)
        assert not self._uses_bn, "DINOv2 is ViT-only; got a BatchNorm backbone"
        self.n_global = h_params.get("n_global_views", self.N_GLOBAL_VIEWS)

        src = backbone.encoder
        in_chans = src.patch_embed.proj.weight.shape[1]
        vit = timm.create_model(
            self.VIT_NAME, pretrained=False, in_chans=in_chans, num_classes=0,
            img_size=getattr(backbone, "img_size", 224),
            dynamic_img_size=True,    
            init_values=1e-5,          
        )
        vit.load_state_dict(src.state_dict(), strict=False)

        self.teacher_backbone = MaskedVisionTransformerTIMM(
            vit=vit, antialias=False, pos_embed_initialization="skip")
        self.student_backbone = copy.deepcopy(self.teacher_backbone)
        update_drop_path_rate(self.student_backbone.vit,
                              drop_path_rate=self.DROP_PATH_RATE, mode="uniform")
        utils.deactivate_requires_grad(self.teacher_backbone)
        self.teacher_backbone.eval()

        feat_dim = vit.num_features

        def make_head():
            return DINOv2ProjectionHead(
                input_dim=feat_dim, hidden_dim=self.PROJ_HIDDEN,
                bottleneck_dim=self.BOTTLENECK, output_dim=self.OUTPUT_DIM)

        t_dino, s_dino = make_head(), make_head()
        if self.IBOT_SEPARATE_HEAD:
            t_ibot, s_ibot = make_head(), make_head()
        else:
            t_ibot, s_ibot = t_dino, s_dino

        self.teacher_head = _DINOv2Head(t_dino, t_ibot)
        self.student_head = _DINOv2Head(s_dino, s_ibot)
        self.student_head.load_state_dict(self.teacher_head.state_dict())
        utils.deactivate_requires_grad(self.teacher_head)
        self.teacher_head.eval()

        self.dino_criterion = DINOLoss(output_dim=self.OUTPUT_DIM)
        self.ibot_criterion = IBOTPatchLoss(output_dim=self.OUTPUT_DIM)
        self.koleo_criterion = KoLeoLoss()

        del self.backbone

    @property
    def backbone(self):
        return self.student_backbone

    @backbone.setter
    def backbone(self, value):
        self._init_backbone = value

    def _heads(self):
        return [self.student_head]

    @torch.no_grad()
    def get_embeddings(self, batch: torch.Tensor) -> torch.Tensor:
        return self.student_backbone.encode(batch)[:, 0]        # CLS token

    def forward(self, x):
        return self.get_embeddings(x)

    def _teacher_temp(self) -> float:
        warmup = int(min(30, self.max_epochs) / self.max_epochs
                     * self.trainer.estimated_stepping_batches)
        return linear_warmup_schedule(step=self.global_step, warmup_steps=warmup,
                                      start_value=0.04, end_value=0.07)

    def _loss(self, views):
        global_views = torch.cat(views[:self.n_global])
        local_views = (torch.cat(views[self.n_global:])
                       if len(views) > self.n_global else None)

        B = len(global_views)
        seq_len = self.teacher_backbone.sequence_length
        H, W = self.teacher_backbone.vit.patch_embed.grid_size
        mask = global_views.new_zeros((B, seq_len), dtype=torch.bool)
        block_mask = random_block_mask(size=(B, H, W), device=mask.device)
        mask[:, 1:] = block_mask.flatten(start_dim=1)

        with torch.no_grad():
            t_feats = self.teacher_backbone.encode(global_views)
            t_cls_out = self.teacher_head.dino_head(t_feats[:, 0])
            t_masked_out = self.teacher_head.ibot_head(t_feats[mask])

        s_feats = self.student_backbone.encode(global_views, mask=mask)
        s_cls_token = s_feats[:, 0]
        s_cls_out = self.student_head.dino_head(s_cls_token)
        s_masked_out = self.student_head.ibot_head(s_feats[mask])

        if local_views is not None:
            s_local = self.student_backbone.encode(local_views)[:, 0]
            s_all_cls = torch.cat([s_cls_out, self.student_head.dino_head(s_local)])
        else:
            s_all_cls = s_cls_out

        teacher_temp = self._teacher_temp()
        dino_loss = self.dino_criterion(
            teacher_out=t_cls_out.chunk(self.n_global),
            student_out=s_all_cls.chunk(len(views)),
            teacher_temp=teacher_temp)
        ibot_loss = self.ibot_criterion(
            teacher_out=t_masked_out, student_out=s_masked_out,
            mask=block_mask, teacher_temp=teacher_temp)
        koleo_loss = self.KOLEO_WEIGHT * sum(
            self.koleo_criterion(t) for t in s_cls_token.chunk(self.n_global))

        self.log_dict({"train_dino": dino_loss, "train_ibot": ibot_loss,
                       "train_koleo": koleo_loss}, on_step=False, on_epoch=True)
        return dino_loss + ibot_loss + koleo_loss

    def on_before_optimizer_step(self, optimizer, *args):
        if self.current_epoch < 1:                    # freeze output layer
            for group in optimizer.param_groups:
                if "last_layer" in group.get("name", ""):
                    group["lr"] = 0.0
        wd = cosine_schedule(step=self.global_step,
                             max_steps=self.trainer.estimated_stepping_batches,
                             start_value=self.WD_SCHEDULE[0],
                             end_value=self.WD_SCHEDULE[1])
        for group in optimizer.param_groups:
            if group.get("weight_decay", 0.0) != 0.0:
                group["weight_decay"] = wd

    def on_train_batch_end(self, outputs, batch, batch_idx):
        m = cosine_schedule(step=self.global_step,
                            max_steps=self.trainer.estimated_stepping_batches,
                            start_value=self.base_momentum, end_value=1.0)
        utils.update_momentum(self.student_backbone, self.teacher_backbone, m=m)
        utils.update_momentum(self.student_head, self.teacher_head, m=m)
        sync_buffers(self.student_backbone, self.teacher_backbone)
        sync_buffers(self.student_head, self.teacher_head)
        return super().on_train_batch_end(outputs, batch, batch_idx)

    def configure_optimizers(self):
        params = build_param_groups(
            backbone=self.student_backbone, heads=self._heads(),
            lr=self.lr, wd=self.weight_decay)
        optim = build_optimizer(self.OPTIM_NAME, False, params,
                                self.lr, self.weight_decay)
        return {"optimizer": optim,
                "lr_scheduler": build_scheduler(self.trainer, optim)}