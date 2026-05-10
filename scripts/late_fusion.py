from __future__ import annotations
"""中文注释：对空间域和频域预测做 late fusion，并在验证集上搜索最优 alpha。"""

import argparse
import csv
import math
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_VAL_SPATIAL_CSV = Path("outputs/val_predictions_spatial.csv")
DEFAULT_TEST_SPATIAL_CSV = Path("outputs/test_predictions_spatial.csv")
DEFAULT_VAL_FREQUENCY_CSV = Path("outputs/val_predictions_frequency.csv")
DEFAULT_TEST_FREQUENCY_CSV = Path("outputs/test_predictions_frequency.csv")
DEFAULT_RESULTS_TXT = Path("outputs/late_fusion_results.txt")
DEFAULT_VAL_OUTPUT_CSV = Path("outputs/val_predictions_late_fusion.csv")
DEFAULT_TEST_OUTPUT_CSV = Path("outputs/test_predictions_late_fusion.csv")


def parse_args() -> argparse.Namespace:
    """中文注释：解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Late-fuse spatial and frequency prediction CSV files."
    )
    parser.add_argument("--val-spatial-csv", type=Path, default=DEFAULT_VAL_SPATIAL_CSV)
    parser.add_argument("--test-spatial-csv", type=Path, default=DEFAULT_TEST_SPATIAL_CSV)
    parser.add_argument("--val-frequency-csv", type=Path, default=DEFAULT_VAL_FREQUENCY_CSV)
    parser.add_argument("--test-frequency-csv", type=Path, default=DEFAULT_TEST_FREQUENCY_CSV)
    parser.add_argument("--results-txt", type=Path, default=DEFAULT_RESULTS_TXT)
    parser.add_argument("--val-output-csv", type=Path, default=DEFAULT_VAL_OUTPUT_CSV)
    parser.add_argument("--test-output-csv", type=Path, default=DEFAULT_TEST_OUTPUT_CSV)
    return parser.parse_args()


def parse_label(value: str) -> int:
    """中文注释：兼容 real/fake 和 0/1 两种标签格式。"""
    normalized = value.strip().lower()
    if normalized in {"real", "0"}:
        return 0
    if normalized in {"fake", "1"}:
        return 1
    raise ValueError(f"Unsupported true_label value: {value}")


def load_prediction_csv(csv_path: Path) -> dict[str, dict[str, str | int | float]]:
    """中文注释：读取单个预测 CSV，并按 face_path 建索引。"""
    if not csv_path.exists():
        raise FileNotFoundError(f"Prediction CSV does not exist: {csv_path}")

    rows_by_path: dict[str, dict[str, str | int | float]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            face_path = row["face_path"]
            if face_path in rows_by_path:
                raise ValueError(f"Duplicate face_path found in {csv_path}: {face_path}")

            rows_by_path[face_path] = {
                "face_path": face_path,
                "true_label": parse_label(row["true_label"]),
                "predicted_score": float(row["predicted_score"]),
            }

    if not rows_by_path:
        raise ValueError(f"Prediction CSV is empty: {csv_path}")

    return rows_by_path


def merge_predictions(
    spatial_csv: Path,
    frequency_csv: Path,
) -> list[dict[str, str | int | float]]:
    """中文注释：按 face_path 合并空间域和频域预测结果。"""
    spatial_rows = load_prediction_csv(spatial_csv)
    frequency_rows = load_prediction_csv(frequency_csv)

    spatial_paths = set(spatial_rows.keys())
    frequency_paths = set(frequency_rows.keys())
    if spatial_paths != frequency_paths:
        missing_in_frequency = sorted(spatial_paths - frequency_paths)
        missing_in_spatial = sorted(frequency_paths - spatial_paths)
        raise ValueError(
            "Prediction CSV face_path mismatch. "
            f"Missing in frequency: {missing_in_frequency[:5]}; "
            f"Missing in spatial: {missing_in_spatial[:5]}"
        )

    merged_rows: list[dict[str, str | int | float]] = []
    for face_path in sorted(spatial_paths):
        spatial_row = spatial_rows[face_path]
        frequency_row = frequency_rows[face_path]

        if spatial_row["true_label"] != frequency_row["true_label"]:
            raise ValueError(f"Label mismatch for face_path: {face_path}")

        merged_rows.append(
            {
                "face_path": face_path,
                "true_label": int(spatial_row["true_label"]),
                "spatial_score": float(spatial_row["predicted_score"]),
                "frequency_score": float(frequency_row["predicted_score"]),
            }
        )

    return merged_rows


def apply_alpha(
    rows: list[dict[str, str | int | float]],
    alpha: float,
) -> list[dict[str, str | int | float]]:
    """中文注释：根据 alpha 融合空间域和频域分数。"""
    fused_rows: list[dict[str, str | int | float]] = []

    for row in rows:
        spatial_score = float(row["spatial_score"])
        frequency_score = float(row["frequency_score"])
        fused_score = alpha * spatial_score + (1.0 - alpha) * frequency_score
        predicted_label = 1 if fused_score >= 0.5 else 0

        fused_rows.append(
            {
                "face_path": row["face_path"],
                "true_label": int(row["true_label"]),
                "predicted_score": fused_score,
                "predicted_label": predicted_label,
            }
        )

    return fused_rows


def compute_metrics(rows: list[dict[str, str | int | float]]) -> dict[str, float]:
    """中文注释：计算融合结果的分类指标。"""
    y_true = [int(row["true_label"]) for row in rows]
    y_score = [float(row["predicted_score"]) for row in rows]
    y_pred = [int(row["predicted_label"]) for row in rows]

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
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def search_best_alpha(
    rows: list[dict[str, str | int | float]],
    metric_name: str,
) -> tuple[float, dict[str, float]]:
    """中文注释：从 0.00 到 1.00 搜索某个指标最优的 alpha。"""
    best_alpha = 0.0
    best_rows = apply_alpha(rows, best_alpha)
    best_metrics = compute_metrics(best_rows)
    best_value = best_metrics[metric_name]

    for step in range(101):
        alpha = step / 100.0
        fused_rows = apply_alpha(rows, alpha)
        metrics = compute_metrics(fused_rows)
        metric_value = metrics[metric_name]

        if metric_value > best_value:
            best_alpha = alpha
            best_metrics = metrics
            best_value = metric_value

    return best_alpha, best_metrics


def format_metric_block(split_name: str, alpha: float, metrics: dict[str, float]) -> list[str]:
    """中文注释：把一组结果格式化为可读文本。"""
    roc_auc_text = "nan" if math.isnan(metrics["roc_auc"]) else f"{metrics['roc_auc']:.4f}"
    return [
        f"{split_name} @ alpha={alpha:.2f}",
        f"  accuracy: {metrics['accuracy']:.4f}",
        f"  precision: {metrics['precision']:.4f}",
        f"  recall: {metrics['recall']:.4f}",
        f"  f1: {metrics['f1']:.4f}",
        f"  roc_auc: {roc_auc_text}",
        f"  balanced_accuracy: {metrics['balanced_accuracy']:.4f}",
    ]


def save_fused_predictions(
    rows: list[dict[str, str | int | float]],
    output_csv: Path,
) -> None:
    """中文注释：保存 late fusion 后的逐样本预测结果。"""
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["face_path", "true_label", "predicted_score", "predicted_label"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "face_path": row["face_path"],
                    "true_label": "fake" if int(row["true_label"]) == 1 else "real",
                    "predicted_score": f"{float(row['predicted_score']):.6f}",
                    "predicted_label": "fake" if int(row["predicted_label"]) == 1 else "real",
                }
            )


def main() -> None:
    """中文注释：主流程，执行 late fusion 搜索、评估和结果导出。"""
    args = parse_args()

    val_rows = merge_predictions(args.val_spatial_csv, args.val_frequency_csv)
    test_rows = merge_predictions(args.test_spatial_csv, args.test_frequency_csv)

    best_f1_alpha, _ = search_best_alpha(val_rows, "f1")
    best_bal_acc_alpha, _ = search_best_alpha(val_rows, "balanced_accuracy")

    selected_alphas = [
        ("alpha=0.50", 0.50),
        ("best validation F1 alpha", best_f1_alpha),
        ("best validation balanced accuracy alpha", best_bal_acc_alpha),
    ]

    output_lines: list[str] = []
    for title, alpha in selected_alphas:
        val_fused_rows = apply_alpha(val_rows, alpha)
        test_fused_rows = apply_alpha(test_rows, alpha)
        val_metrics = compute_metrics(val_fused_rows)
        test_metrics = compute_metrics(test_fused_rows)

        output_lines.append(title)
        output_lines.extend(format_metric_block("validation", alpha, val_metrics))
        output_lines.extend(format_metric_block("test", alpha, test_metrics))
        output_lines.append("")

    args.results_txt.parent.mkdir(parents=True, exist_ok=True)
    with args.results_txt.open("w", encoding="utf-8") as file:
        file.write("\n".join(output_lines).rstrip() + "\n")

    best_val_fused_rows = apply_alpha(val_rows, best_f1_alpha)
    best_test_fused_rows = apply_alpha(test_rows, best_f1_alpha)
    save_fused_predictions(best_val_fused_rows, args.val_output_csv)
    save_fused_predictions(best_test_fused_rows, args.test_output_csv)

    for line in output_lines:
        print(line)

    print(f"Saved results to: {args.results_txt.as_posix()}")
    print(f"Saved val predictions to: {args.val_output_csv.as_posix()}")
    print(f"Saved test predictions to: {args.test_output_csv.as_posix()}")


if __name__ == "__main__":
    main()
