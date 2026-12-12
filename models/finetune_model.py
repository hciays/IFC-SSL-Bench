import lightning as L
import torch

from torch import nn, Tensor, set_grad_enabled
from torch.optim import AdamW
from torchmetrics import MetricCollection
from torchmetrics.classification import (MulticlassAccuracy, MulticlassAUROC,
                                         MulticlassF1Score)

class FinetuneModel(L.LightningModule):
    def __init__(
            self, 
            backbone: nn.Module, 
            n_classes: int, 
            cls_weights,
            freeze: bool = False,
            lr=5e-5, 
            weight_decay=1e-4,
    ):
        super().__init__()
        # trined model backbone
        self.backbone = backbone
        feat_dim = self.backbone.feat_dim
        # attach untrained head for classification
        self.head = nn.Linear(feat_dim, n_classes)
        self.loss_function = nn.CrossEntropyLoss(weight=Tensor(cls_weights))
        
        self.freeze_encoder: bool = freeze
        self.lr = lr
        self.weight_decay = weight_decay

        if self.freeze_encoder:
            for p in self.backbone.parameters():
                p.requires_grad = False

        metrics = MetricCollection({
            "acc":   MulticlassAccuracy(num_classes=n_classes, average="micro"),
            "f1m":   MulticlassF1Score(num_classes=n_classes, average="macro"),
            "auroc": MulticlassAUROC(num_classes=n_classes, average="macro"),
        })
        self.train_metrics = metrics.clone(prefix="ft_train_")
        self.val_metrics   = metrics.clone(prefix="ft_val_")
        self.test_metrics  = metrics.clone(prefix="ft_test_")
        
        self.train_losses = []
        self.train_loss_epoch = []
        self._epoch_loss_sum = 0.0
        self._step_count = 0

    def forward(self, batch):
        # if fine-tune then don't freeze weights
        with set_grad_enabled(not self.freeze_encoder):
            feats = self.backbone(batch)
        return self.head(feats)
    
    def on_train_epoch_start(self):
        if self.freeze_encoder:
            self.backbone.eval()

    @staticmethod
    def _unpack(batch):
        return (batch["image"], batch["label"]) if isinstance(batch, dict) else batch

    def _step(self, batch, mode):
        imgs, labels = self._unpack(batch)
        logits = self.forward(imgs)
        loss = self.loss_function(logits, labels)

        metrics = getattr(self, f"{mode}_metrics")
        metrics.update(torch.softmax(logits, dim=1), labels)

        self.log(f"ft_{mode}_loss", loss, on_step=(mode == "train"), on_epoch=True,
                 prog_bar=True, sync_dist=True)
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=(mode == "val"))
        return loss

    def training_step(self, batch, _):
        loss = self._step(batch, "ft_train")
        self.train_losses.append(loss.item())
        # epoch aggregation
        self._epoch_loss_sum += float(loss.item())
        self._step_count += 1

        return loss
    
    def validation_step(self, batch, _): 
        return self._step(batch, "ft_val")
    
    def test_step(self, batch, _): 
        return self._step(batch, "ft_test")

    def predict_step(self, batch, _, __=0):
        imgs, labels = self._unpack(batch)
        return {"logits": self.forward(imgs).detach(), "labels": labels.detach()}
    
    def on_train_epoch_end(self):
        if self._step_count > 0:
            mean_loss = self._epoch_loss_sum / self._step_count
            self.train_loss_epoch.append(mean_loss)
            print(f"Epoch {self.current_epoch + 1}/{self.trainer.max_epochs} | loss = {mean_loss:.4f}")
    
    def on_validation_epoch_end(self):
        m = self.trainer.callback_metrics.get("ft_val_f1m", None)
        if m is not None:
            print(f"Epoch {self.current_epoch + 1}/{self.trainer.max_epochs} | f1_m = {float(m):.4f}")

    def configure_optimizers(self):
        return AdamW(filter(lambda p: p.requires_grad, self.parameters()),
                     lr=self.lr, weight_decay=self.weight_decay)
    
    @torch.no_grad()
    def get_embeddings(self, batch):
        feats = self.backbone(batch)
        return feats.flatten(start_dim=1) if feats.ndim > 2 else feats
