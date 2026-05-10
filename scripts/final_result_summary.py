from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from _analysis_utils import (
    aggregate_predictions_to_video_level,
    ensure_parent_dir,
    format_table_for_print,
    get_prediction_variant_name,
    load_prediction_dataframe,
)


PREDICTION_CSVS = [
    Path("outputs/test_predictions_spatial.csv"),
    Path("outputs/test_predictions_frequency.csv"),
    Path("outputs/test_predictions_dual_stream.csv"),
    Path("outputs/test_predictions_late_fusion.csv"),
]
OUTPUT_CSV = Path("outputs/final_model_comparison.csv")
DEFAULT_THRESHOLD = 0.5


def compute_metrics_with_threshold(
    df: pd.DataFrame,
    threshold: float,
) -> dict[str, float]:
    if df.empty:
        return {
            "accuracy": math.nan,
            "precision": math.nan,
            "recall": math.nan,
            "f1": math.nan,
            "roc_auc": math.nan,
            "balanced_accuracy": math.nan,
            "tn": math.nan,
            "fp": math.nan,
            "fn": math.nan,
            "tp": math.nan,
        }

    y_true = df["true_label_int"].astype(int)
    y_score = df["predicted_score"].astype(float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    if y_true.nunique() < 2:
        roc_auc = math.nan
    else:
        positive_scores = y_score[y_true == 1]
        negative_scores = y_score[y_true == 0]
        win_count = 0.0
        for positive_score in positive_scores.tolist():
            win_count += float((positive_score > negative_scores).sum())
            win_count += 0.5 * float((positive_score == negative_scores).sum())
        roc_auc = win_count / float(len(positive_scores) * len(negative_scores))

    accuracy = (tp + tn) / float(len(df))
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    specificity = tn / float(tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "balanced_accuracy": float(balanced_accuracy),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def build_result_row(
    model_name: str,
    level: str,
    df: pd.DataFrame,
) -> dict[str, object]:
    metrics = compute_metrics_with_threshold(df, DEFAULT_THRESHOLD)
    return {
        "model_name": model_name,
        "level": level,
        "threshold": DEFAULT_THRESHOLD,
        "num_samples": int(len(df)),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
    }


def main() -> None:
    result_rows: list[dict[str, object]] = []

    for prediction_csv in PREDICTION_CSVS:
        frame_df = load_prediction_dataframe(prediction_csv)
        video_df = aggregate_predictions_to_video_level(frame_df, prediction_csv)
        model_name = get_prediction_variant_name(prediction_csv)

        result_rows.append(build_result_row(model_name, "frame_level", frame_df))
        result_rows.append(build_result_row(model_name, "video_level", video_df))

    results_df = pd.DataFrame(result_rows)
    ensure_parent_dir(OUTPUT_CSV)
    results_df.to_csv(OUTPUT_CSV, index=False)

    print(format_table_for_print(results_df))
    print(f"Saved final model comparison to: {OUTPUT_CSV.as_posix()}")


if __name__ == "__main__":
    main()
