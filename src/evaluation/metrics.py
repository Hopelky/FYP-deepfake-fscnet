from __future__ import annotations
"""中文注释：二分类评估指标工具函数，支持 logits 或概率输入。"""

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def to_numpy_array(values) -> np.ndarray:
    """中文注释：把 torch tensor、list 或 numpy 数据统一转为 numpy。"""
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        values = values.numpy()
    return np.asarray(values)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """中文注释：把 logits 转换为概率。"""
    return 1.0 / (1.0 + np.exp(-x))


def prepare_binary_scores(scores) -> np.ndarray:
    """中文注释：规范化模型输出，统一得到一维正类分数。"""
    scores = to_numpy_array(scores).astype(np.float32)

    if scores.ndim == 2:
        if scores.shape[1] == 1:
            scores = scores[:, 0]
        elif scores.shape[1] == 2:
            scores = scores[:, 1]
        else:
            raise ValueError("Binary classification scores must have shape (N,), (N, 1) or (N, 2)")

    if scores.ndim != 1:
        raise ValueError("Binary classification scores must be one-dimensional after processing")

    if np.all((scores >= 0.0) & (scores <= 1.0)):
        return scores

    return sigmoid(scores)


def prepare_binary_labels(labels) -> np.ndarray:
    """中文注释：规范化二分类标签，并校验标签只能是 0/1。"""
    labels = to_numpy_array(labels).astype(np.int64).reshape(-1)

    unique_labels = set(np.unique(labels).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError("Ground-truth labels must be binary values: 0 or 1")

    return labels


def compute_binary_classification_metrics(scores, labels, threshold: float = 0.5) -> dict[str, float]:
    """中文注释：计算 accuracy、precision、recall、f1 和 roc_auc。"""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")

    y_score = prepare_binary_scores(scores)
    y_true = prepare_binary_labels(labels)

    if len(y_score) != len(y_true):
        raise ValueError("Scores and labels must have the same length")

    y_pred = (y_score >= threshold).astype(np.int64)

    try:
        roc_auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        roc_auc = math.nan

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
    }
