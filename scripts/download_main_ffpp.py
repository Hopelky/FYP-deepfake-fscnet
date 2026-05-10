from __future__ import annotations

import subprocess
import sys
from pathlib import Path

OUTDIR = Path(r"D:\deepfake-fscnet\data\raw\ffpp")
SCRIPT = Path(r".\scripts\download_ffpp.py")

TASKS = [
    ("original", 200),
    ("Deepfakes", 50),
    ("Face2Face", 50),
    ("FaceSwap", 50),
    ("NeuralTextures", 50),
]

SERVER = "EU2"
COMP = "c23"
TYPE = "videos"


def run_task(dataset: str, num_videos: int) -> None:
    cmd = [
        sys.executable,
        str(SCRIPT),
        str(OUTDIR),
        "-d",
        dataset,
        "-c",
        COMP,
        "-t",
        TYPE,
        "-n",
        str(num_videos),
        "--server",
        SERVER,
    ]
    print(f"\n=== Downloading {dataset} ({num_videos}) ===")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    for dataset, num_videos in TASKS:
        run_task(dataset, num_videos)

    print("\nAll downloads completed successfully.")


if __name__ == "__main__":
    main()