from __future__ import annotations

import argparse
from pathlib import Path

from _analysis_utils import (
    FAKE_MANIPULATION_TYPES,
    aggregate_predictions_to_video_level,
    build_metrics_dataframe,
    compute_binary_metrics,
    ensure_parent_dir,
    format_table_for_print,
    get_prediction_variant_name,
    load_prediction_dataframe,
)


DEFAULT_PREDICTION_CSV = Path("outputs/test_predictions_late_fusion.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析视频级预测结果。")
    parser.add_argument("--prediction-csv", type=Path, default=DEFAULT_PREDICTION_CSV)
    parser.add_argument("--predictions-output-csv", type=Path, default=None)
    parser.add_argument("--metrics-output-csv", type=Path, default=None)
    return parser.parse_args()


def build_predictions_output_path(
    prediction_csv: Path,
    output_csv: Path | None,
) -> Path:
    if output_csv is not None:
        return output_csv
    variant_name = get_prediction_variant_name(prediction_csv)
    return Path("outputs") / f"video_level_predictions_{variant_name}.csv"


def build_metrics_output_path(
    prediction_csv: Path,
    output_csv: Path | None,
) -> Path:
    if output_csv is not None:
        return output_csv
    variant_name = get_prediction_variant_name(prediction_csv)
    return Path("outputs") / f"video_level_metrics_{variant_name}.csv"


def main() -> None:
    args = parse_args()
    predictions_output_csv = build_predictions_output_path(
        args.prediction_csv,
        args.predictions_output_csv,
    )
    metrics_output_csv = build_metrics_output_path(
        args.prediction_csv,
        args.metrics_output_csv,
    )

    frame_df = load_prediction_dataframe(args.prediction_csv)
    video_df = aggregate_predictions_to_video_level(frame_df, args.prediction_csv)

    metric_rows: list[dict[str, object]] = []
    overall_metrics = compute_binary_metrics(video_df, count_column_name="num_videos")
    overall_metrics["comparison"] = "overall"
    metric_rows.append(overall_metrics)

    for manipulation_type in FAKE_MANIPULATION_TYPES:
        subset = video_df[video_df["manipulation_type"].isin(["original", manipulation_type])].copy()
        subset_metrics = compute_binary_metrics(subset, count_column_name="num_videos")
        subset_metrics["comparison"] = f"original_vs_{manipulation_type}"
        metric_rows.append(subset_metrics)

    metrics_df = build_metrics_dataframe(metric_rows, count_column_name="num_videos")

    ensure_parent_dir(predictions_output_csv)
    ensure_parent_dir(metrics_output_csv)
    video_df[
        [
            "video_id",
            "manipulation_type",
            "true_label",
            "predicted_score",
            "predicted_label",
            "num_frames",
        ]
    ].to_csv(predictions_output_csv, index=False)
    metrics_df.to_csv(metrics_output_csv, index=False)

    print(format_table_for_print(metrics_df))
    print(f"Saved video-level predictions to: {predictions_output_csv.as_posix()}")
    print(f"Saved video-level metrics to: {metrics_output_csv.as_posix()}")


if __name__ == "__main__":
    main()
