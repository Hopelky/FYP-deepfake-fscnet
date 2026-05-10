from __future__ import annotations
"""中文注释：按视频粒度切分训练、验证、测试集，避免同视频泄漏。"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_INPUT_CSV = Path("data/splits/face_metadata.csv")
DEFAULT_OUTPUT_DIR = Path("data/splits")
DEFAULT_TRAIN_RATIO = 0.7
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15
DEFAULT_SEED = 42
SUPPORTED_MANIPULATION_TYPES = (
    "original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
)
FIELDNAMES = ["dataset", "video_name", "face_path", "label", "manipulation_type"]
REQUIRED_INPUT_COLUMNS = ("video_id",)


def parse_args() -> argparse.Namespace:
    """中文注释：解析数据切分脚本参数。"""
    parser = argparse.ArgumentParser(
        description="Split face metadata into train, val and test CSV files by video."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Input face metadata CSV. Default: {DEFAULT_INPUT_CSV.as_posix()}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for split CSV files. Default: {DEFAULT_OUTPUT_DIR.as_posix()}",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help=f"Train split ratio. Default: {DEFAULT_TRAIN_RATIO}",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help=f"Validation split ratio. Default: {DEFAULT_VAL_RATIO}",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
        help=f"Test split ratio. Default: {DEFAULT_TEST_RATIO}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed. Default: {DEFAULT_SEED}",
    )
    return parser.parse_args()


def load_rows(input_csv: Path) -> list[dict[str, str]]:
    """中文注释：读取人脸级元数据 CSV。"""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    with input_csv.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing_columns = [
            column for column in REQUIRED_INPUT_COLUMNS if column not in (reader.fieldnames or [])
        ]
        if missing_columns:
            raise ValueError(
                "Input CSV is missing required columns: "
                + ", ".join(missing_columns)
            )
        return list(reader)


def infer_manipulation_type(dataset: str) -> str:
    if dataset.lower() == "original":
        manipulation_type = "original"
    else:
        manipulation_type = dataset

    if manipulation_type not in SUPPORTED_MANIPULATION_TYPES:
        raise ValueError(f"Unsupported manipulation_type: {manipulation_type}")

    return manipulation_type


def attach_manipulation_type(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    enriched_rows: list[dict[str, str]] = []

    for row in rows:
        enriched_row = dict(row)
        enriched_row["manipulation_type"] = infer_manipulation_type(row["dataset"])
        enriched_rows.append(enriched_row)

    return enriched_rows


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """中文注释：校验 train/val/test 比例是否合法。"""
    ratios = [train_ratio, val_ratio, test_ratio]
    if any(ratio < 0 for ratio in ratios):
        raise ValueError("Split ratios must be non-negative")

    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-8:
        raise ValueError("Split ratios must sum to 1.0")


def group_rows_by_video_id(
    rows: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    """中文注释：先按 video_name 分组，后续切分基于视频而不是单张图片。"""
    grouped_rows: dict[str, list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        grouped_rows[row["video_id"]].append(row)

    return grouped_rows


def group_videos_by_manipulation_type(
    video_rows: dict[str, list[dict[str, str]]],
) -> dict[str, list[str]]:
    """中文注释：按 manipulation_type 分桶，保证每种操作类型分别切分。"""
    videos_by_manipulation_type: dict[str, list[str]] = defaultdict(list)

    for video_id, rows in video_rows.items():
        labels = {row["label"] for row in rows}
        if len(labels) != 1:
            raise ValueError(f"Video has mixed labels: {video_id}")

        manipulation_types = {row["manipulation_type"] for row in rows}
        if len(manipulation_types) != 1:
            raise ValueError(f"Video has mixed manipulation_type values: {video_id}")

        manipulation_type = rows[0]["manipulation_type"]
        videos_by_manipulation_type[manipulation_type].append(video_id)

    return videos_by_manipulation_type


def allocate_counts(
    total_items: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, int]:
    """中文注释：根据比例分配每个标签桶中 train/val/test 的视频数量。"""
    raw_counts = {
        "train": total_items * train_ratio,
        "val": total_items * val_ratio,
        "test": total_items * test_ratio,
    }
    counts = {name: int(value) for name, value in raw_counts.items()}

    assigned = sum(counts.values())
    remainder = total_items - assigned

    if remainder > 0:
        order = sorted(
            raw_counts,
            key=lambda name: (raw_counts[name] - counts[name], raw_counts[name]),
            reverse=True,
        )
        for index in range(remainder):
            counts[order[index % len(order)]] += 1

    return counts


def split_videos_for_label(
    video_ids: list[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    rng: random.Random,
) -> dict[str, set[str]]:
    """中文注释：对单个标签桶执行随机切分。"""
    shuffled_videos = list(video_ids)
    rng.shuffle(shuffled_videos)

    counts = allocate_counts(
        total_items=len(shuffled_videos),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    train_end = counts["train"]
    val_end = train_end + counts["val"]

    return {
        "train": set(shuffled_videos[:train_end]),
        "val": set(shuffled_videos[train_end:val_end]),
        "test": set(shuffled_videos[val_end:]),
    }


def build_split_rows(
    video_rows: dict[str, list[dict[str, str]]],
    split_videos: dict[str, set[str]],
) -> dict[str, list[dict[str, str]]]:
    """中文注释：根据视频切分结果回填出图片级 CSV 行。"""
    split_rows = {"train": [], "val": [], "test": []}

    for split_name, video_ids in split_videos.items():
        for video_id in sorted(video_ids):
            split_rows[split_name].extend(video_rows[video_id])

    return split_rows


def get_output_fieldnames() -> list[str]:
    fieldnames = list(FIELDNAMES)
    if "video_id" not in fieldnames:
        fieldnames.append("video_id")
    return fieldnames


def save_split(rows: list[dict[str, str]], output_path: Path) -> None:
    """中文注释：保存单个 split 的 CSV 文件。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=get_output_fieldnames())
        writer.writeheader()
        writer.writerows(rows)


def print_split_counts(split_name: str, rows: list[dict[str, str]]) -> None:
    """中文注释：打印某个 split 的视频数、图片数和标签分布。"""
    label_counts = Counter(row["label"] for row in rows)
    manipulation_counts = Counter(row["manipulation_type"] for row in rows)
    video_id_count = len({row["video_id"] for row in rows})
    video_name_count = len({row["video_name"] for row in rows})

    print(
        f"{split_name}: video_ids={video_id_count}, "
        f"video_names={video_name_count}, images={len(rows)}"
    )
    print(f"  label counts: {dict(sorted(label_counts.items()))}")
    print(f"  manipulation_type counts: {dict(sorted(manipulation_counts.items()))}")


def main() -> None:
    """中文注释：主流程，读取元数据并生成 train/val/test 三份切分文件。"""
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    rows = attach_manipulation_type(load_rows(args.input_csv))
    video_rows = group_rows_by_video_id(rows)
    videos_by_manipulation_type = group_videos_by_manipulation_type(video_rows)
    rng = random.Random(args.seed)

    split_videos = {"train": set(), "val": set(), "test": set()}
    for manipulation_type in SUPPORTED_MANIPULATION_TYPES:
        video_ids = videos_by_manipulation_type.get(manipulation_type, [])
        if not video_ids:
            continue

        type_split = split_videos_for_label(
            video_ids=video_ids,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            rng=rng,
        )
        for split_name in split_videos:
            split_videos[split_name].update(type_split[split_name])

    split_rows = build_split_rows(video_rows, split_videos)

    train_path = args.output_dir / "train.csv"
    val_path = args.output_dir / "val.csv"
    test_path = args.output_dir / "test.csv"

    save_split(split_rows["train"], train_path)
    save_split(split_rows["val"], val_path)
    save_split(split_rows["test"], test_path)

    print(f"Saved train split to: {train_path.as_posix()}")
    print(f"Saved val split to: {val_path.as_posix()}")
    print(f"Saved test split to: {test_path.as_posix()}")
    print_split_counts("train", split_rows["train"])
    print_split_counts("val", split_rows["val"])
    print_split_counts("test", split_rows["test"])


if __name__ == "__main__":
    main()
