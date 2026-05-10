from __future__ import annotations

import argparse
from pathlib import Path

from _analysis_utils import (
    FAKE_MANIPULATION_TYPES,
    build_metrics_dataframe,
    compute_binary_metrics,
    ensure_parent_dir,
    format_table_for_print,
    get_prediction_variant_name,
    load_prediction_dataframe,
)


DEFAULT_PREDICTION_CSV = Path("outputs/test_predictions_late_fusion.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析帧级预测结果。")
    parser.add_argument("--prediction-csv", type=Path, default=DEFAULT_PREDICTION_CSV)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def build_output_path(prediction_csv: Path, output_csv: Path | None) -> Path:
    if output_csv is not None:
        return output_csv
    variant_name = get_prediction_variant_name(prediction_csv)
    return Path("outputs") / f"per_manipulation_metrics_{variant_name}.csv"


def main() -> None:
    args = parse_args()
    output_csv = build_output_path(args.prediction_csv, args.output_csv)
    df = load_prediction_dataframe(args.prediction_csv)

    metric_rows: list[dict[str, object]] = []

    overall_metrics = compute_binary_metrics(df, count_column_name="num_samples")
    overall_metrics["comparison"] = "overall"
    metric_rows.append(overall_metrics)

    for manipulation_type in FAKE_MANIPULATION_TYPES:
        subset = df[df["manipulation_type"].isin(["original", manipulation_type])].copy()
        subset_metrics = compute_binary_metrics(subset, count_column_name="num_samples")
        subset_metrics["comparison"] = f"original_vs_{manipulation_type}"
        metric_rows.append(subset_metrics)

    metrics_df = build_metrics_dataframe(metric_rows, count_column_name="num_samples")
    ensure_parent_dir(output_csv)
    metrics_df.to_csv(output_csv, index=False)

    print(format_table_for_print(metrics_df))
    print(f"Saved per-manipulation metrics to: {output_csv.as_posix()}")


if __name__ == "__main__":
    main()
