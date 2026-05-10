from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from _analysis_utils import (
    KNOWN_MANIPULATION_TYPES,
    ensure_parent_dir,
    format_table_for_print,
    load_split_dataframe,
)


DEFAULT_TRAIN_CSV = Path("data/splits/train.csv")
DEFAULT_VAL_CSV = Path("data/splits/val.csv")
DEFAULT_TEST_CSV = Path("data/splits/test.csv")
DEFAULT_OUTPUT_CSV = Path("outputs/split_summary.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总 train/val/test 划分统计信息。")
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    return parser.parse_args()


def summarise_split(split_name: str, csv_path: Path) -> dict[str, object]:
    df = load_split_dataframe(csv_path)
    row: dict[str, object] = {
        "split": split_name,
        "num_images": int(len(df)),
        "num_videos": int(df["video_id"].nunique()),
        "real_images": int((df["label"] == "real").sum()),
        "fake_images": int((df["label"] == "fake").sum()),
        "real_videos": int(df.loc[df["label"] == "real", "video_id"].nunique()),
        "fake_videos": int(df.loc[df["label"] == "fake", "video_id"].nunique()),
    }

    for manipulation_type in KNOWN_MANIPULATION_TYPES:
        mask = df["manipulation_type"] == manipulation_type
        row[f"{manipulation_type}_images"] = int(mask.sum())
        row[f"{manipulation_type}_videos"] = int(df.loc[mask, "video_id"].nunique())

    return row


def main() -> None:
    args = parse_args()

    rows = [
        summarise_split("train", args.train_csv),
        summarise_split("val", args.val_csv),
        summarise_split("test", args.test_csv),
    ]

    summary_df = pd.DataFrame(rows)
    ensure_parent_dir(args.output_csv)
    summary_df.to_csv(args.output_csv, index=False)

    print(format_table_for_print(summary_df))
    print(f"Saved split summary to: {args.output_csv.as_posix()}")


if __name__ == "__main__":
    main()
