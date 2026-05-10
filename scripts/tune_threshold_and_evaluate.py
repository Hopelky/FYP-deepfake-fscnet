from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from _analysis_utils import (
    METRIC_COLUMNS,
    ensure_parent_dir,
    format_table_for_print,
    get_prediction_variant_name,
    load_prediction_dataframe,
)


DEFAULT_VAL_CSV = Path("outputs/val_predictions_late_fusion.csv")
DEFAULT_TEST_CSV = Path("outputs/test_predictions_late_fusion.csv")
THRESHOLD_VALUES = [step / 100.0 for step in range(5, 96)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于验证集搜索阈值并在测试集上评估。")
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def resolve_output_csv(
    val_csv: Path,
    test_csv: Path,
    output_csv: Path | None,
) -> Path:
    if output_csv is not None:
        return output_csv

    val_variant = get_prediction_variant_name(val_csv)
    test_variant = get_prediction_variant_name(test_csv)
    if val_variant != test_variant:
        raise ValueError(
            "验证集和测试集预测文件的模型名不一致: "
            f"{val_csv.as_posix()} -> {val_variant}, "
            f"{test_csv.as_posix()} -> {test_variant}"
        )

    return Path("outputs") / f"threshold_tuning_{test_variant}.csv"


def compute_metrics_at_threshold(
    df: pd.DataFrame,
    threshold: float,
    include_confusion_matrix: bool,
) -> dict[str, float]:
    if df.empty:
        metrics: dict[str, float] = {metric_name: math.nan for metric_name in METRIC_COLUMNS}
        metrics.update({"tn": math.nan, "fp": math.nan, "fn": math.nan, "tp": math.nan})
        return metrics

    y_true = df["true_label_int"].astype(int)
    y_score = df["predicted_score"].astype(float)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    if y_true.nunique() < 2:
        roc_auc = math.nan
    else:
        rank_df = pd.DataFrame({"y_true": y_true, "y_score": y_score})
        positive_scores = rank_df.loc[rank_df["y_true"] == 1, "y_score"]
        negative_scores = rank_df.loc[rank_df["y_true"] == 0, "y_score"]
        win_count = 0.0
        for positive_score in positive_scores.tolist():
            win_count += float((positive_score > negative_scores).sum())
            win_count += 0.5 * float((positive_score == negative_scores).sum())
        roc_auc = win_count / float(len(positive_scores) * len(negative_scores))

    precision_denominator = tp + fp
    recall_denominator = tp + fn
    specificity_denominator = tn + fp
    accuracy = (tp + tn) / float(len(df))
    precision = tp / precision_denominator if precision_denominator > 0 else 0.0
    recall = tp / recall_denominator if recall_denominator > 0 else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    sensitivity = recall
    specificity = tn / specificity_denominator if specificity_denominator > 0 else 0.0
    balanced_accuracy = 0.5 * (sensitivity + specificity)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "balanced_accuracy": float(balanced_accuracy),
    }

    if include_confusion_matrix:
        metrics.update(
            {
                "tn": float(tn),
                "fp": float(fp),
                "fn": float(fn),
                "tp": float(tp),
            }
        )
    else:
        metrics.update({"tn": math.nan, "fp": math.nan, "fn": math.nan, "tp": math.nan})

    return metrics


def find_best_threshold(
    df: pd.DataFrame,
    metric_name: str,
) -> tuple[float, dict[str, float]]:
    if df.empty:
        raise ValueError("验证集预测为空，无法搜索阈值。")

    best_threshold = THRESHOLD_VALUES[0]
    best_metrics = compute_metrics_at_threshold(
        df,
        threshold=best_threshold,
        include_confusion_matrix=False,
    )
    best_metric_value = best_metrics[metric_name]

    for threshold in THRESHOLD_VALUES[1:]:
        current_metrics = compute_metrics_at_threshold(
            df,
            threshold=threshold,
            include_confusion_matrix=False,
        )
        current_metric_value = current_metrics[metric_name]
        if current_metric_value > best_metric_value:
            best_threshold = threshold
            best_metrics = current_metrics
            best_metric_value = current_metric_value

    return best_threshold, best_metrics


def build_result_row(
    selection_name: str,
    selected_threshold: float,
    validation_metrics: dict[str, float],
    test_metrics: dict[str, float],
) -> dict[str, object]:
    row: dict[str, object] = {
        "selection_rule": selection_name,
        "selected_threshold": selected_threshold,
    }

    for metric_name in METRIC_COLUMNS:
        row[f"val_{metric_name}"] = validation_metrics[metric_name]
    for metric_name in METRIC_COLUMNS:
        row[f"test_{metric_name}"] = test_metrics[metric_name]

    row["test_tn"] = int(test_metrics["tn"]) if not math.isnan(test_metrics["tn"]) else math.nan
    row["test_fp"] = int(test_metrics["fp"]) if not math.isnan(test_metrics["fp"]) else math.nan
    row["test_fn"] = int(test_metrics["fn"]) if not math.isnan(test_metrics["fn"]) else math.nan
    row["test_tp"] = int(test_metrics["tp"]) if not math.isnan(test_metrics["tp"]) else math.nan
    return row


def main() -> None:
    args = parse_args()
    output_csv = resolve_output_csv(args.val_csv, args.test_csv, args.output_csv)

    val_df = load_prediction_dataframe(args.val_csv)
    test_df = load_prediction_dataframe(args.test_csv)
    if test_df.empty:
        raise ValueError("测试集预测为空，无法评估阈值。")

    best_f1_threshold, best_f1_val_metrics = find_best_threshold(val_df, "f1")
    best_balanced_accuracy_threshold, best_balanced_accuracy_val_metrics = find_best_threshold(
        val_df,
        "balanced_accuracy",
    )

    result_rows = [
        build_result_row(
            selection_name="best_validation_f1",
            selected_threshold=best_f1_threshold,
            validation_metrics=best_f1_val_metrics,
            test_metrics=compute_metrics_at_threshold(
                test_df,
                threshold=best_f1_threshold,
                include_confusion_matrix=True,
            ),
        ),
        build_result_row(
            selection_name="best_validation_balanced_accuracy",
            selected_threshold=best_balanced_accuracy_threshold,
            validation_metrics=best_balanced_accuracy_val_metrics,
            test_metrics=compute_metrics_at_threshold(
                test_df,
                threshold=best_balanced_accuracy_threshold,
                include_confusion_matrix=True,
            ),
        ),
    ]

    results_df = pd.DataFrame(result_rows)
    ensure_parent_dir(output_csv)
    results_df.to_csv(output_csv, index=False)

    print(format_table_for_print(results_df))
    print(f"Saved threshold tuning results to: {output_csv.as_posix()}")


if __name__ == "__main__":
    main()
