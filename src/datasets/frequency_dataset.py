from __future__ import annotations
"""中文注释：频域数据集，读取人脸图像并转换为 DCT 频谱输入。"""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.fft import dct
from torch.utils.data import Dataset


LABEL_MAP = {
    "real": 0,
    "fake": 1,
}


class FrequencyDataset(Dataset):
    """中文注释：读取 CSV 中的人脸图像路径，输出单通道频域张量和二分类标签。"""

    def __init__(
        self,
        csv_path: str | Path,
        image_column: str = "face_path",
        label_column: str = "label",
        image_size: int = 224,
        eps: float = 1e-6,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.image_column = image_column
        self.label_column = label_column
        self.image_size = image_size
        self.eps = eps
        self.samples = self._load_samples()

    def _load_samples(self) -> list[dict[str, str | int]]:
        """中文注释：读取 CSV 并转换为内部样本列表。"""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file does not exist: {self.csv_path}")

        samples: list[dict[str, str | int]] = []
        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                if self.image_column not in row:
                    raise KeyError(f"Missing image column: {self.image_column}")
                if self.label_column not in row:
                    raise KeyError(f"Missing label column: {self.label_column}")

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

    def _compute_2d_dct(self, image_array: np.ndarray) -> np.ndarray:
        """中文注释：对二维图像做 DCT，按行和列各执行一次。"""
        dct_rows = dct(image_array, axis=0, norm="ortho")
        dct_2d = dct(dct_rows, axis=1, norm="ortho")
        return dct_2d

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """中文注释：读取单张图像，提取 Y 通道频谱，并返回 1xHxW 张量。"""
        sample = self.samples[index]
        image_path = Path(sample["image_path"])
        label = int(sample["label"])

        if not image_path.exists():
            raise FileNotFoundError(f"Image file does not exist: {image_path}")

        image = Image.open(image_path).convert("RGB")
        image = image.convert("YCbCr")
        y_channel, _, _ = image.split()
        y_channel = y_channel.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

        y_array = np.asarray(y_channel, dtype=np.float32) / 255.0
        dct_array = self._compute_2d_dct(y_array)
        spectrum = np.log1p(np.abs(dct_array))

        mean = float(spectrum.mean())
        std = float(spectrum.std())
        spectrum = (spectrum - mean) / max(std, self.eps)

        tensor = torch.from_numpy(spectrum).float().unsqueeze(0)
        return tensor, label
