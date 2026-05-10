from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
from tqdm import tqdm


DEFAULT_INPUT_CSV = Path("data/splits/video_inventory.csv")
DEFAULT_OUTPUT_DIR = Path("data/interim/frames")
DEFAULT_OUTPUT_CSV = Path("data/splits/frame_metadata.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract frames from videos listed in the inventory CSV."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Input inventory CSV. Default: {DEFAULT_INPUT_CSV.as_posix()}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output frame directory. Default: {DEFAULT_OUTPUT_DIR.as_posix()}",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output metadata CSV. Default: {DEFAULT_OUTPUT_CSV.as_posix()}",
    )
    parser.add_argument(
        "--every-n-frames",
        type=int,
        required=True,
        help="Save one frame every N frames.",
    )
    parser.add_argument(
        "--max-frames-per-video",
        type=int,
        default=None,
        help="Maximum number of extracted frames to keep for each video.",
    )
    return parser.parse_args()


def load_inventory(input_csv: Path) -> list[dict[str, str]]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    with input_csv.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader)


def infer_label(dataset: str) -> str:
    if dataset.lower() == "original":
        return "real"
    return "fake"


def infer_manipulation_type(dataset: str) -> str:
    if dataset.lower() == "original":
        return "original"
    return dataset


def infer_video_id(manipulation_type: str, video_name: str) -> str:
    return f"{manipulation_type}__{video_name}"


def save_metadata(rows: list[dict[str, str]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset",
                "video_name",
                "frame_path",
                "label",
                "manipulation_type",
                "video_id",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def sample_positions_evenly(total_count: int, target_count: int) -> list[int]:
    if target_count >= total_count:
        return list(range(total_count))

    if target_count == 1:
        return [0]

    last_position = total_count - 1
    positions: list[int] = []

    for sample_index in range(target_count):
        position = round(sample_index * last_position / (target_count - 1))

        if positions and position <= positions[-1]:
            position = positions[-1] + 1

        remaining_slots = target_count - sample_index - 1
        max_position = last_position - remaining_slots
        if position > max_position:
            position = max_position

        positions.append(position)

    return positions


def keep_sampled_frame_records(
    frame_records: list[tuple[Path, dict[str, str]]],
    max_frames_per_video: int | None,
) -> list[dict[str, str]]:
    if max_frames_per_video is None or len(frame_records) <= max_frames_per_video:
        return [metadata for _, metadata in frame_records]

    kept_positions = set(sample_positions_evenly(len(frame_records), max_frames_per_video))
    kept_rows: list[dict[str, str]] = []

    for position, (frame_path, metadata) in enumerate(frame_records):
        if position in kept_positions:
            kept_rows.append(metadata)
            continue

        if frame_path.exists():
            frame_path.unlink()

    return kept_rows


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    every_n_frames: int,
    max_frames_per_video: int | None,
    dataset: str,
    video_name: str,
) -> list[dict[str, str]]:
    frame_records: list[tuple[Path, dict[str, str]]] = []
    label = infer_label(dataset)
    manipulation_type = infer_manipulation_type(dataset)
    video_id = infer_video_id(manipulation_type, video_name)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        tqdm.write(f"Skip broken video: {video_path.as_posix()}")
        return []

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    video_output_dir = output_dir / dataset / video_name
    video_output_dir.mkdir(parents=True, exist_ok=True)

    frame_index = 0
    saved_count = 0

    frame_bar = tqdm(
        total=total_frames if total_frames > 0 else None,
        desc=video_name,
        unit="frame",
        leave=False,
    )

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_index % every_n_frames == 0:
                frame_filename = f"{frame_index:06d}.jpg"
                frame_path = video_output_dir / frame_filename
                write_ok = cv2.imwrite(str(frame_path), frame)

                if write_ok:
                    metadata_row = {
                        "dataset": dataset,
                        "video_name": video_name,
                        "frame_path": frame_path.as_posix(),
                        "label": label,
                        "manipulation_type": manipulation_type,
                        "video_id": video_id,
                    }
                    frame_records.append((frame_path, metadata_row))
                    saved_count += 1
                else:
                    tqdm.write(f"Skip unwritable frame: {frame_path.as_posix()}")

            frame_index += 1
            frame_bar.update(1)
    finally:
        frame_bar.close()
        capture.release()

    if frame_index == 0:
        tqdm.write(f"Skip empty video: {video_path.as_posix()}")
        return []

    metadata_rows = keep_sampled_frame_records(frame_records, max_frames_per_video)

    if len(metadata_rows) < saved_count:
        tqdm.write(
            f"Saved {len(metadata_rows)} sampled frames from {video_name} "
            f"(from {saved_count} candidates)"
        )
    else:
        tqdm.write(f"Saved {saved_count} frames from {video_name}")

    return metadata_rows


def main() -> None:
    args = parse_args()

    if args.every_n_frames <= 0:
        raise ValueError("--every-n-frames must be a positive integer")
    if args.max_frames_per_video is not None and args.max_frames_per_video <= 0:
        raise ValueError("--max-frames-per-video must be a positive integer")

    inventory_rows = load_inventory(args.input_csv)
    all_metadata_rows: list[dict[str, str]] = []

    for row in tqdm(inventory_rows, desc="Videos", unit="video"):
        dataset = row["dataset"]
        video_name = row["video_name"]
        video_path = Path(row["video_path"])

        if not video_path.exists():
            tqdm.write(f"Skip missing video: {video_path.as_posix()}")
            continue

        try:
            video_rows = extract_video_frames(
                video_path=video_path,
                output_dir=args.output_dir,
                every_n_frames=args.every_n_frames,
                max_frames_per_video=args.max_frames_per_video,
                dataset=dataset,
                video_name=video_name,
            )
        except Exception as exc:
            tqdm.write(f"Skip failed video: {video_path.as_posix()} ({exc})")
            continue

        all_metadata_rows.extend(video_rows)

    save_metadata(all_metadata_rows, args.output_csv)
    print(f"Saved metadata to: {args.output_csv.as_posix()}")
    print(f"Total frames saved: {len(all_metadata_rows)}")


if __name__ == "__main__":
    main()
