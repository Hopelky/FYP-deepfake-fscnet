from __future__ import annotations
"""中文注释：基于验证集预测结果搜索最优分类阈值，并在测试集上评估。"""

import argparse
import csv
from pathlib import Path

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score


DEFAULT_VAL_CSV = Path("outputs/val_predictions.csv")
DEFAULT_TEST_CSV = Path("outputs/test_predictions.csv")
DEFAULT_OUTPUT_TXT = Path("outputs/threshold_tuning_results.txt")


def parse_args() -> argparse.Namespace:
    """中文注释：解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Tune binary classification thresholds using validation predictions."
    )
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--output-txt", type=Path, default=DEFAULT_OUTPUT_TXT)
    return parser.parse_args()


def parse_label(value: str) -> int:
    """中文注释：兼容 real/fake 和 0/1 两种标签格式。"""
    normalized = value.strip().lower()
    if normalized in {"real", "0"}:
        return 0
    if normalized in {"fake", "1"}:
        return 1
    raise ValueError(f"Unsupported true_label value: {value}")


def load_predictions(csv_path: Path) -> list[dict[str, float | int | str]]:
    """中文注释：读取预测 CSV，并规范化标签与分数。"""
    if not csv_path.exists():
        raise FileNotFoundError(f"Prediction CSV does not exist: {csv_path}")

    rows: list[dict[str, float | int | str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(
                {
                    "face_path": row["face_path"],
                    "true_label": parse_label(row["true_label"]),
                    "predicted_score": float(row["predicted_score"]),
                }
            )

    if not rows:
        raise ValueError(f"Prediction CSV is empty: {csv_path}")

    return rows


def compute_metrics(rows: list[dict[str, float | int | str]], threshold: float) -> dict[str, float]:
    """中文注释：在给定阈值下计算分类指标。"""
    y_true = [int(row["true_label"]) for row in rows]
    y_score = [float(row["predicted_score"]) for row in rows]
    y_pred = [1 if score >= threshold else 0 for score in y_score]

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def find_best_threshold(rows: list[dict[str, float | int | str]], metric_name: str) -> tuple[float, dict[str, float]]:
    """中文注释：从 0.00 到 1.00 搜索指定指标最优的阈值。"""
    best_threshold = 0.5
    best_metrics = compute_metrics(rows, best_threshold)
    best_value = best_metrics[metric_name]

    for step in range(101):
        threshold = step / 100.0
        metrics = compute_metrics(rows, threshold)
        metric_value = metrics[metric_name]

        if metric_value > best_value:
            best_threshold = threshold
            best_metrics = metrics
            best_value = metric_value

    return best_threshold, best_metrics


def format_metrics(split_name: str, threshold: float, metrics: dict[str, float]) -> list[str]:
    """中文注释：把一组指标整理成可打印文本。"""
    return [
        f"{split_name} @ threshold={threshold:.2f}",
        f"  accuracy: {metrics['accuracy']:.4f}",
        f"  precision: {metrics['precision']:.4f}",
        f"  recall: {metrics['recall']:.4f}",
        f"  f1: {metrics['f1']:.4f}",
        f"  balanced_accuracy: {metrics['balanced_accuracy']:.4f}",
    ]


def main() -> None:
    """中文注释：主流程，搜索阈值并在验证集和测试集上报告结果。"""
    args = parse_args()

    val_rows = load_predictions(args.val_csv)
    test_rows = load_predictions(args.test_csv)

    default_threshold = 0.50
    best_f1_threshold, best_f1_val_metrics = find_best_threshold(val_rows, "f1")
    best_bal_acc_threshold, best_bal_acc_val_metrics = find_best_threshold(val_rows, "balanced_accuracy")

    result_sections = [
        ("threshold = 0.50", default_threshold),
        ("best validation F1 threshold", best_f1_threshold),
        ("best validation balanced accuracy threshold", best_bal_acc_threshold),
    ]

    output_lines = []
    for title, threshold in result_sections:
        output_lines.append(title)
        output_lines.extend(format_metrics("validation", threshold, compute_metrics(val_rows, threshold)))
        output_lines.extend(format_metrics("test", threshold, compute_metrics(test_rows, threshold)))
        output_lines.append("")

    args.output_txt.parent.mkdir(parents=True, exist_ok=True)
    with args.output_txt.open("w", encoding="utf-8") as file:
        file.write("\n".join(output_lines).rstrip() + "\n")

    for line in output_lines:
        print(line)


if __name__ == "__main__":
    main()
