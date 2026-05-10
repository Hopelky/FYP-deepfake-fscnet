from __future__ import annotations
"""中文注释：通用图像数据集类，从 CSV 读取图像路径和标签。"""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


LABEL_MAP = {
    # 中文注释：二分类标签映射，real 为 0，fake 为 1。
    "real": 0,
    "fake": 1,
}


class ImageDataset(Dataset):
    """中文注释：最小可用的 PyTorch 图像分类数据集封装。"""
    def __init__(
        self,
        csv_path: str | Path,
        transform=None,
        image_column: str = "face_path",
        label_column: str = "label",
    ) -> None:
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.image_column = image_column
        self.label_column = label_column
        self.samples = self._load_samples()

    def _load_samples(self) -> list[dict[str, str | int]]:
        """中文注释：读取 CSV 并转换成内部样本列表。"""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file does not exist: {self.csv_path}")

        samples: list[dict[str, str | int]] = []
        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                label_name = row[self.label_column].strip().lower()
                if label_name not in LABEL_MAP:
                    raise ValueError(f"Unsupported label: {row[self.label_column]}")

                samples.append(
                    {
                        "image_path": row[self.image_column],
                        "label": LABEL_MAP[label_name],
                    }
                )

        return samples

    def __len__(self) -> int:
        """中文注释：返回样本数量。"""
        return len(self.samples)

    def __getitem__(self, index: int):
        """中文注释：读取单张图像，应用变换，并返回图像与整数标签。"""
        sample = self.samples[index]
        image_path = Path(sample["image_path"])
        label = int(sample["label"])

        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return image, label
