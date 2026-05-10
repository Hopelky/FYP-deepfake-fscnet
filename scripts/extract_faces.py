from __future__ import annotations
"""中文注释：从帧图像中检测最大人脸并裁剪为固定尺寸。"""

import argparse
import csv
from pathlib import Path

import cv2
from tqdm import tqdm


DEFAULT_INPUT_CSV = Path("data/splits/frame_metadata.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed/faces")
DEFAULT_OUTPUT_CSV = Path("data/splits/face_metadata.csv")
DEFAULT_FACE_SIZE = 224
DEFAULT_CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
REQUIRED_INPUT_COLUMNS = ("manipulation_type", "video_id")


def parse_args() -> argparse.Namespace:
    """中文注释：解析人脸裁剪脚本的命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Detect faces from extracted frames and save cropped face images."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Input frame metadata CSV. Default: {DEFAULT_INPUT_CSV.as_posix()}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output face directory. Default: {DEFAULT_OUTPUT_DIR.as_posix()}",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output face metadata CSV. Default: {DEFAULT_OUTPUT_CSV.as_posix()}",
    )
    parser.add_argument(
        "--cascade-path",
        type=Path,
        default=DEFAULT_CASCADE_PATH,
        help=f"OpenCV Haar cascade path. Default: {DEFAULT_CASCADE_PATH.as_posix()}",
    )
    return parser.parse_args()


def load_metadata(input_csv: Path) -> list[dict[str, str]]:
    """中文注释：读取帧级元数据 CSV。"""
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


def create_face_detector(cascade_path: Path) -> cv2.CascadeClassifier:
    """中文注释：加载 OpenCV 的 Haar 人脸检测器。"""
    if not cascade_path.exists():
        raise FileNotFoundError(f"Cascade file does not exist: {cascade_path}")

    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Failed to load cascade file: {cascade_path}")

    return detector


def detect_largest_face(
    image,
    detector: cv2.CascadeClassifier,
) -> tuple[int, int, int, int] | None:
    """中文注释：检测当前图像中面积最大的人脸框。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(faces) == 0:
        return None

    return max(faces, key=lambda face: face[2] * face[3])


def crop_and_resize_face(image, face_box: tuple[int, int, int, int], face_size: int):
    """中文注释：按人脸框裁剪图像，并缩放到统一大小。"""
    x, y, w, h = face_box
    face = image[y : y + h, x : x + w]
    return cv2.resize(face, (face_size, face_size), interpolation=cv2.INTER_AREA)


def save_metadata(rows: list[dict[str, str]], output_csv: Path) -> None:
    """中文注释：保存人脸级元数据，供训练阶段读取。"""
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset",
                "video_name",
                "face_path",
                "label",
                "manipulation_type",
                "video_id",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def process_frame(
    row: dict[str, str],
    detector: cv2.CascadeClassifier,
    output_dir: Path,
    face_size: int,
) -> tuple[str, dict[str, str] | None]:
    """中文注释：处理单张帧图像，返回处理状态和可选的元数据结果。"""
    dataset = row["dataset"]
    video_name = row["video_name"]
    frame_path = Path(row["frame_path"])
    label = row["label"]
    manipulation_type = row["manipulation_type"]
    video_id = row["video_id"]

    if not frame_path.exists():
        tqdm.write(f"Skip missing frame: {frame_path.as_posix()}")
        return "missing", None

    image = cv2.imread(str(frame_path))
    if image is None:
        tqdm.write(f"Skip unreadable frame: {frame_path.as_posix()}")
        return "unreadable", None

    # 中文注释：只保留最大人脸，符合当前最小可用基线设定。
    face_box = detect_largest_face(image, detector)
    if face_box is None:
        tqdm.write(f"No face detected: {frame_path.as_posix()}")
        return "no_face", None

    face_image = crop_and_resize_face(image, face_box, face_size)

    face_filename = f"{frame_path.stem}.jpg"
    face_path = output_dir / dataset / video_name / face_filename
    face_path.parent.mkdir(parents=True, exist_ok=True)

    write_ok = cv2.imwrite(str(face_path), face_image)
    if not write_ok:
        tqdm.write(f"Skip unwritable face: {face_path.as_posix()}")
        return "unwritable", None

    return "saved", {
        "dataset": dataset,
        "video_name": video_name,
        "face_path": face_path.as_posix(),
        "label": label,
        "manipulation_type": manipulation_type,
        "video_id": video_id,
    }


def main() -> None:
    """中文注释：主流程，批量读取帧图像并导出人脸裁剪结果。"""
    args = parse_args()

    detector = create_face_detector(args.cascade_path)
    frame_rows = load_metadata(args.input_csv)
    face_rows: list[dict[str, str]] = []
    skipped_no_face = 0

    for row in tqdm(frame_rows, desc="Frames", unit="frame"):
        try:
            status, face_row = process_frame(
                row=row,
                detector=detector,
                output_dir=args.output_dir,
                face_size=DEFAULT_FACE_SIZE,
            )
        except Exception as exc:
            tqdm.write(f"Skip failed frame: {row.get('frame_path', 'unknown')} ({exc})")
            continue

        if status == "no_face":
            skipped_no_face += 1

        if face_row is None:
            continue

        face_rows.append(face_row)

    save_metadata(face_rows, args.output_csv)
    print(f"Saved metadata to: {args.output_csv.as_posix()}")
    print(f"Total faces saved: {len(face_rows)}")
    print(f"Frames skipped without face: {skipped_no_face}")


if __name__ == "__main__":
    main()
