from __future__ import annotations
"""中文注释：双流二分类训练器，负责训练、验证、日志与最佳权重保存。"""

import math
from pathlib import Path

import torch
import torch.nn as nn

from src.evaluation.metrics import compute_binary_classification_metrics


class DualStreamTrainer:
    """中文注释：适配双流输入的最小可复用训练器。"""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module | None = None,
        device: str | torch.device | None = None,
        checkpoint_path: str | Path = "outputs/best_dual_stream_model.pt",
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion or nn.BCEWithLogitsLoss()
        self.checkpoint_path = Path(checkpoint_path)
        self.best_val_auc = float("-inf")
        self.history: list[dict[str, float | int]] = []

    def fit(self, train_loader, val_loader, num_epochs: int) -> list[dict[str, float | int]]:
        """中文注释：执行多轮训练，并在每轮结束后做验证。"""
        for epoch in range(1, num_epochs + 1):
            train_metrics = self.train_one_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            epoch_log = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
                "train_f1": train_metrics["f1"],
                "train_roc_auc": train_metrics["roc_auc"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_roc_auc": val_metrics["roc_auc"],
            }
            self.history.append(epoch_log)

            self.log_epoch(epoch_log)
            self.save_best_checkpoint(epoch, val_metrics)

        return self.history

    def train_one_epoch(self, data_loader) -> dict[str, float]:
        """中文注释：执行一轮训练并汇总训练集指标。"""
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        all_logits: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        for spatial_x, frequency_x, labels in data_loader:
            spatial_x = spatial_x.to(self.device)
            frequency_x = frequency_x.to(self.device)
            labels = labels.to(self.device).float()

            self.optimizer.zero_grad()

            logits = self.model(spatial_x, frequency_x).squeeze(1)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            batch_size = spatial_x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

        return self._build_epoch_metrics(total_loss, total_samples, all_logits, all_labels)

    @torch.no_grad()
    def validate(self, data_loader) -> dict[str, float]:
        """中文注释：在验证集上前向推理并汇总指标，不更新梯度。"""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_logits: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        for spatial_x, frequency_x, labels in data_loader:
            spatial_x = spatial_x.to(self.device)
            frequency_x = frequency_x.to(self.device)
            labels = labels.to(self.device).float()

            logits = self.model(spatial_x, frequency_x).squeeze(1)
            loss = self.criterion(logits, labels)

            batch_size = spatial_x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

        return self._build_epoch_metrics(total_loss, total_samples, all_logits, all_labels)

    def _build_epoch_metrics(
        self,
        total_loss: float,
        total_samples: int,
        all_logits: list[torch.Tensor],
        all_labels: list[torch.Tensor],
    ) -> dict[str, float]:
        """中文注释：把整轮累计的 logits 和标签汇总成最终指标。"""
        if total_samples == 0:
            raise ValueError("Data loader is empty")

        logits = torch.cat(all_logits, dim=0)
        labels = torch.cat(all_labels, dim=0)
        metrics = compute_binary_classification_metrics(logits, labels)
        metrics["loss"] = total_loss / total_samples
        return metrics

    def save_best_checkpoint(self, epoch: int, val_metrics: dict[str, float]) -> None:
        """中文注释：根据验证集 AUC 保存当前最优模型。"""
        val_auc = val_metrics["roc_auc"]
        if math.isnan(val_auc):
            return

        if val_auc <= self.best_val_auc:
            return

        self.best_val_auc = val_auc
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_metrics": val_metrics,
            },
            self.checkpoint_path,
        )
        print(f"Saved best checkpoint to: {self.checkpoint_path.as_posix()}")

    def log_epoch(self, epoch_log: dict[str, float | int]) -> None:
        """中文注释：打印当前 epoch 的训练和验证日志。"""
        print(
            f"Epoch {epoch_log['epoch']}: "
            f"train_loss={epoch_log['train_loss']:.4f}, "
            f"train_acc={epoch_log['train_accuracy']:.4f}, "
            f"train_precision={epoch_log['train_precision']:.4f}, "
            f"train_recall={epoch_log['train_recall']:.4f}, "
            f"train_f1={epoch_log['train_f1']:.4f}, "
            f"train_auc={epoch_log['train_roc_auc']:.4f}, "
            f"val_loss={epoch_log['val_loss']:.4f}, "
            f"val_acc={epoch_log['val_accuracy']:.4f}, "
            f"val_precision={epoch_log['val_precision']:.4f}, "
            f"val_recall={epoch_log['val_recall']:.4f}, "
            f"val_f1={epoch_log['val_f1']:.4f}, "
            f"val_auc={epoch_log['val_roc_auc']:.4f}"
        )
