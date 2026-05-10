from __future__ import annotations
"""中文注释：空间域训练入口脚本，负责加载数据、训练模型、评估并保存图表。"""

import argparse
import csv
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

from src.datasets.image_dataset import ImageDataset
from src.evaluation.metrics import compute_binary_classification_metrics, prepare_binary_scores
from src.models.spatial_model import SpatialModel
from src.training.trainer import BinaryClassificationTrainer


DEFAULT_TRAIN_CSV = Path("data/splits/train.csv")
DEFAULT_VAL_CSV = Path("data/splits/val.csv")
DEFAULT_TEST_CSV = Path("data/splits/test.csv")
DEFAULT_CHECKPOINT_DIR = Path("outputs/checkpoints")
DEFAULT_FIGURE_DIR = Path("outputs/figures")
DEFAULT_VAL_PREDICTIONS_CSV = Path("outputs/val_predictions_spatial.csv")
DEFAULT_TEST_PREDICTIONS_CSV = Path("outputs/test_predictions_spatial.csv")
DEFAULT_IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 10
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_NUM_WORKERS = 0
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
LABEL_NAME_MAP = {0: "real", 1: "fake"}
MODEL_TAG = "spatial"


def set_random_seed(seed: int = 42) -> None:
    """中文注释：固定随机种子，尽量保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    """中文注释：解析命令行参数，便于从终端直接启动训练。"""
    parser = argparse.ArgumentParser(
        description="Train a spatial ResNet18 model for real/fake image classification."
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def build_transforms(train: bool) -> transforms.Compose:
    """中文注释：构建训练或验证/测试阶段使用的图像预处理流程。"""
    transform_steps = [transforms.Resize((DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))]

    if train:
        # 中文注释：训练阶段加入轻量数据增强，避免基线过拟合。
        transform_steps.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        )

    transform_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(transform_steps)


def build_dataloaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader, DataLoader]:
    """中文注释：根据 train/val/test 三个 CSV 构建 DataLoader。"""
    train_dataset = ImageDataset(args.train_csv, transform=build_transforms(train=True))
    val_dataset = ImageDataset(args.val_csv, transform=build_transforms(train=False))
    test_dataset = ImageDataset(args.test_csv, transform=build_transforms(train=False))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    return train_loader, val_loader, test_loader


@torch.no_grad()
def predict(model: torch.nn.Module, data_loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """中文注释：在评估阶段收集整套数据的 logits 和标签。"""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for images, labels in data_loader:
        images = images.to(device)
        logits = model(images).squeeze(1)
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())

    if not all_logits:
        raise ValueError("Data loader is empty")

    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def add_figure_tag(fig: plt.Figure, tag: str) -> None:
    fig.text(
        0.02,
        0.98,
        f"model: {tag}",
        ha="left",
        va="top",
        fontsize=11,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "black", "boxstyle": "round,pad=0.3"},
    )


def save_confusion_matrix(labels: torch.Tensor, scores: torch.Tensor, output_path: Path) -> None:
    """中文注释：基于测试集预测结果保存混淆矩阵图。"""
    y_true = labels.numpy()
    y_score = prepare_binary_scores(scores)
    y_pred = (y_score >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["real", "fake"],
    )
    display.plot(ax=ax, colorbar=False)
    ax.set_title("Test Confusion Matrix")
    add_figure_tag(fig, MODEL_TAG)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_training_curves(history: list[dict[str, float | int]], output_path: Path) -> None:
    """中文注释：把训练历史保存为损失曲线和指标曲线。"""
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    train_auc = [float(row["train_roc_auc"]) for row in history]
    val_auc = [float(row["val_roc_auc"]) for row in history]
    train_f1 = [float(row["train_f1"]) for row in history]
    val_f1 = [float(row["val_f1"]) for row in history]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, label="train_loss")
    axes[0].plot(epochs, val_loss, label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, train_auc, label="train_auc")
    axes[1].plot(epochs, val_auc, label="val_auc")
    axes[1].plot(epochs, train_f1, label="train_f1", linestyle="--")
    axes[1].plot(epochs, val_f1, label="val_f1", linestyle="--")
    axes[1].set_title("AUC and F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    fig.suptitle("Training Curves", fontsize=14, fontweight="bold")
    add_figure_tag(fig, MODEL_TAG)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_test_predictions(
    data_loader: DataLoader,
    labels: torch.Tensor,
    scores: torch.Tensor,
    output_path: Path,
) -> None:
    """中文注释：保存测试集逐样本预测结果，便于后续误差分析。"""
    save_predictions_csv(data_loader, labels, scores, output_path)


def save_predictions_csv(
    data_loader: DataLoader,
    labels: torch.Tensor,
    scores: torch.Tensor,
    output_path: Path,
) -> None:
    """中文注释：保存某个数据集逐样本预测结果到 CSV。"""
    dataset = data_loader.dataset
    samples = getattr(dataset, "samples", None)
    if samples is None:
        raise ValueError("Dataset does not expose samples for prediction export")

    y_true = labels.numpy().tolist()
    y_score = prepare_binary_scores(scores).tolist()
    y_pred = [1 if score >= 0.5 else 0 for score in y_score]

    if len(samples) != len(y_true):
        raise ValueError("Prediction count does not match dataset size")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["face_path", "true_label", "predicted_score", "predicted_label"],
        )
        writer.writeheader()

        for sample, true_label, predicted_score, predicted_label in zip(
            samples, y_true, y_score, y_pred
        ):
            writer.writerow(
                {
                    "face_path": sample["image_path"],
                    "true_label": LABEL_NAME_MAP[int(true_label)],
                    "predicted_score": f"{float(predicted_score):.6f}",
                    "predicted_label": LABEL_NAME_MAP[int(predicted_label)],
                }
            )


def load_best_checkpoint_if_available(
    model: torch.nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> None:
    """中文注释：如果最佳权重存在，则在测试前重新加载。"""
    if not checkpoint_path.exists():
        print(f"Best checkpoint not found, keep current model: {checkpoint_path.as_posix()}")
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded best checkpoint from: {checkpoint_path.as_posix()}")


def print_metrics(split_name: str, metrics: dict[str, float]) -> None:
    """中文注释：统一打印一组评估指标，便于终端查看。"""
    roc_auc = metrics["roc_auc"]
    roc_auc_text = "nan" if math.isnan(roc_auc) else f"{roc_auc:.4f}"
    print(
        f"{split_name}: "
        f"accuracy={metrics['accuracy']:.4f}, "
        f"precision={metrics['precision']:.4f}, "
        f"recall={metrics['recall']:.4f}, "
        f"f1={metrics['f1']:.4f}, "
        f"roc_auc={roc_auc_text}"
    )


def main() -> None:
    """中文注释：主流程，串联数据加载、训练、验证、测试和结果保存。"""
    set_random_seed(42)
    args = parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")

    train_loader, val_loader, test_loader = build_dataloaders(args)

    # 中文注释：这里使用 ResNet18 空间域基线模型。
    model = SpatialModel(pretrained=not args.no_pretrained)
    model = SpatialModel(pretrained=not args.no_pretrained)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    checkpoint_path = args.checkpoint_dir / "best_spatial_model.pt"

    trainer = BinaryClassificationTrainer(
        model=model,
        optimizer=optimizer,
        checkpoint_path=checkpoint_path,
    )

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
    )

    load_best_checkpoint_if_available(trainer.model, checkpoint_path, trainer.device)

    val_logits, val_labels = predict(trainer.model, val_loader, trainer.device)
    test_logits, test_labels = predict(trainer.model, test_loader, trainer.device)
    test_metrics = compute_binary_classification_metrics(test_logits, test_labels)
    print_metrics("test", test_metrics)

    confusion_matrix_path = args.figure_dir / "test_confusion_matrix_spatial.png"
    training_curve_path = args.figure_dir / "training_curves_spatial.png"
    val_predictions_path = DEFAULT_VAL_PREDICTIONS_CSV
    test_predictions_path = DEFAULT_TEST_PREDICTIONS_CSV
    save_confusion_matrix(test_labels, test_logits, confusion_matrix_path)
    save_training_curves(history, training_curve_path)
    save_predictions_csv(val_loader, val_labels, val_logits, val_predictions_path)
    save_test_predictions(test_loader, test_labels, test_logits, test_predictions_path)

    print(f"Saved confusion matrix to: {confusion_matrix_path.as_posix()}")
    print(f"Saved training curves to: {training_curve_path.as_posix()}")
    print(f"Saved val predictions to: {val_predictions_path.as_posix()}")
    print(f"Saved test predictions to: {test_predictions_path.as_posix()}")


if __name__ == "__main__":
    main()
