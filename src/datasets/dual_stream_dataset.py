from __future__ import annotations
"""中文注释：双流数据集，同时返回空间域输入和频域输入。"""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.fft import dct
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


LABEL_MAP = {
    "real": 0,
    "fake": 1,
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DualStreamDataset(Dataset):
    """中文注释：从同一张人脸图像构建空间域输入和频域输入。"""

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
        """中文注释：对二维图像执行两次一维 DCT，得到 2D DCT 频谱。"""
        dct_rows = dct(image_array, axis=0, norm="ortho")
        dct_2d = dct(dct_rows, axis=1, norm="ortho")
        return dct_2d

    def _build_spatial_tensor(self, image: Image.Image) -> torch.Tensor:
        """中文注释：构建空间域 RGB 输入。"""
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        tensor = TF.to_tensor(image)
        tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return tensor

    def _build_frequency_tensor(self, image: Image.Image) -> torch.Tensor:
        """中文注释：构建频域单通道输入。"""
        y_channel, _, _ = image.convert("YCbCr").split()
        y_channel = y_channel.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

        y_array = np.asarray(y_channel, dtype=np.float32) / 255.0
        dct_array = self._compute_2d_dct(y_array)
        spectrum = np.log1p(np.abs(dct_array))

        mean = float(spectrum.mean())
        std = float(spectrum.std())
        spectrum = (spectrum - mean) / max(std, self.eps)

        return torch.from_numpy(spectrum).float().unsqueeze(0)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """中文注释：返回空间域张量、频域张量和二分类标签。"""
        sample = self.samples[index]
        image_path = Path(sample["image_path"])
        label = int(sample["label"])

        if not image_path.exists():
            raise FileNotFoundError(f"Image file does not exist: {image_path}")

        image = Image.open(image_path).convert("RGB")
        spatial_tensor = self._build_spatial_tensor(image)
        frequency_tensor = self._build_frequency_tensor(image)

        return spatial_tensor, frequency_tensor, label
