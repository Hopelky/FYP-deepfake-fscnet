from __future__ import annotations
"""中文注释：递归扫描 FF++ 原始视频目录，并生成视频清单 CSV。"""

import argparse
import csv
from collections import Counter
from pathlib import Path


DEFAULT_INPUT_DIR = Path("data/raw/ffpp")
DEFAULT_OUTPUT_CSV = Path("data/splits/video_inventory.csv")


def infer_dataset_type(video_path: Path, root_dir: Path) -> str:
    """中文注释：根据视频所在路径推断它属于 original 还是某个伪造子数据集。"""
    relative_parts = video_path.relative_to(root_dir).parts

    if "original_sequences" in relative_parts:
        return "original"

    if "manipulated_sequences" in relative_parts:
        index = relative_parts.index("manipulated_sequences")
        if index + 1 < len(relative_parts):
            return relative_parts[index + 1]

    if len(relative_parts) >= 2:
        return relative_parts[0]

    return "unknown"


def collect_video_rows(root_dir: Path) -> list[dict[str, str]]:
    """中文注释：遍历目录下所有 mp4 文件，并整理成 CSV 行。"""
    rows: list[dict[str, str]] = []

    for video_path in sorted(root_dir.rglob("*")):
        if not video_path.is_file():
            continue
        if video_path.suffix.lower() != ".mp4":
            continue

        dataset = infer_dataset_type(video_path, root_dir)
        rows.append(
            {
                "dataset": dataset,
                "video_path": video_path.as_posix(),
                "video_name": video_path.name,
            }
        )

    return rows


def save_inventory(rows: list[dict[str, str]], output_csv: Path) -> None:
    """中文注释：把视频清单写入 video_inventory.csv。"""
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["dataset", "video_path", "video_name"],
        )
        writer.writeheader()
        writer.writerows(rows)


def print_dataset_counts(rows: list[dict[str, str]]) -> None:
    """中文注释：按数据集打印视频数量统计。"""
    counts = Counter(row["dataset"] for row in rows)

    print(f"Total videos: {len(rows)}")
    for dataset in sorted(counts):
        print(f"{dataset}: {counts[dataset]}")


def parse_args() -> argparse.Namespace:
    """中文注释：解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Scan FF++ videos and generate a CSV inventory."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Input video root directory. Default: {DEFAULT_INPUT_DIR.as_posix()}",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output CSV path. Default: {DEFAULT_OUTPUT_CSV.as_posix()}",
    )
    return parser.parse_args()


def main() -> None:
    """中文注释：主流程，扫描视频并保存清单。"""
    args = parse_args()
    input_dir = args.input_dir
    output_csv = args.output_csv

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    rows = collect_video_rows(input_dir)
    save_inventory(rows, output_csv)

    print(f"Saved inventory to: {output_csv.as_posix()}")
    print_dataset_counts(rows)


if __name__ == "__main__":
    main()
