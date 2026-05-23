# Deepfake Detection MSc Dissertation Project
<!-- 中文注释：本项目是硕士论文实验代码包，用于深度伪造检测实验。 -->
## Acknowledgement
This work was completed as part of the MSc Artificial Intelligence dissertation at the School of AI and Advanced Computing, Xi'an Jiaotong-Liverpool University.
I would like to acknowledge Xi'an Jiaotong-Liverpool University and the School of AI and Advanced Computing for providing the academic environment for this dissertation project.
I would also like to thank my supervisor, Professor Md Maruf Hasan, for his guidance, feedback, and support throughout this project.

This repository contains the code and saved outputs for an MSc dissertation project on deepfake detection. The project uses FaceForensics++ c23 videos in a local experiment environment and compares spatial, frequency, dual-stream, and late-fusion detection methods.
<!-- 中文注释：项目使用本地 FaceForensics++ c23 数据，比较空间域、频域、双流模型和后期融合方法。 -->

Raw FaceForensics++ videos are not redistributed in this repository. The code expects users to provide the dataset locally according to the FaceForensics++ terms of use.
<!-- 中文注释：仓库不重新分发原始视频，复现实验需要用户自行准备合法的数据。 -->

## Project Structure
<!-- 中文注释：这里列出主实验流程用到的目录和文件。 -->

```text
deepfake-fscnet/
  train_spatial.py
  train_frequency.py
  train_dual_stream.py
  scripts/
  src/
    datasets/
    models/
    training/
    evaluation/
  data/
    raw/ffpp/
    interim/frames/
    processed/faces/
    splits/
  outputs/
    checkpoints/
    figures/
  final_results/
  requirements.txt
  README.md
```

- `train_spatial.py`: trains the spatial ResNet18-based model.
- `train_frequency.py`: trains the frequency-only CNN model.
- `train_dual_stream.py`: trains the dual-stream spatial-frequency model.
- `scripts/`: data preparation, late fusion, and analysis scripts.
- `src/`: reusable dataset, model, training, and metric code.
- `data/`: local raw videos, extracted frames, cropped faces, and split CSV files.
- `outputs/`: checkpoints, prediction CSV files, metrics, and figures.
- `final_results/`: selected final result files used for dissertation reporting.
<!-- 中文注释：主训练入口在根目录，公共代码在 src，数据和实验输出分别在 data 与 outputs。 -->

## Data Layout
<!-- 中文注释：这里说明本项目期望的 FaceForensics++ c23 本地目录结构。 -->

The expected raw video root is:

```text
data/raw/ffpp/
```

The local experiment environment used the following c23 folders:

```text
data/raw/ffpp/original_sequences/youtube/c23/videos/
data/raw/ffpp/manipulated_sequences/Deepfakes/c23/videos/
data/raw/ffpp/manipulated_sequences/Face2Face/c23/videos/
data/raw/ffpp/manipulated_sequences/FaceSwap/c23/videos/
data/raw/ffpp/manipulated_sequences/NeuralTextures/c23/videos/
```

The local experiment set contains 400 videos: 200 original videos and 50 videos for each of `Deepfakes`, `Face2Face`, `FaceSwap`, and `NeuralTextures`.
<!-- 中文注释：本地实验数据共 400 个视频，包含原始视频和四类伪造视频。 -->

`scripts/download_main_ffpp.py` is a convenience wrapper around `scripts/download_ffpp.py`. It uses a Windows path from the author's local experiment environment:

```text
D:\deepfake-fscnet\data\raw\ffpp
```

This path is not required for reproduction. Other users can change the output path in `scripts/download_main_ffpp.py` or call `scripts/download_ffpp.py` directly with its `output_path` argument.
<!-- 中文注释：这个 Windows 路径只是作者本机实验路径，其他机器可以修改。 -->

## CSV Files
<!-- 中文注释：这里列出项目真实存在并被代码读取的 CSV 文件。 -->

The metadata and split files are stored in `data/splits/`.

- `video_inventory.csv`: `dataset`, `video_path`, `video_name`
- `frame_metadata.csv`: `dataset`, `video_name`, `frame_path`, `label`, `manipulation_type`, `video_id`
- `face_metadata.csv`: `dataset`, `video_name`, `face_path`, `label`, `manipulation_type`, `video_id`
- `train.csv`: `dataset`, `video_name`, `face_path`, `label`, `manipulation_type`, `video_id`
- `val.csv`: `dataset`, `video_name`, `face_path`, `label`, `manipulation_type`, `video_id`
- `test.csv`: `dataset`, `video_name`, `face_path`, `label`, `manipulation_type`, `video_id`

The current split contains 4173 training images, 926 validation images, and 868 test images. The split summary is saved to `outputs/split_summary.csv`.
<!-- 中文注释：训练、验证、测试划分按视频粒度生成，避免同一视频泄漏到多个 split。 -->

## Environment
<!-- 中文注释：这里说明依赖环境的基本信息。 -->

The project is implemented in Python and uses PyTorch, torchvision, NumPy, pandas, scikit-learn, matplotlib, OpenCV, Pillow, SciPy, and tqdm. The file `requirements.txt` is a basic dependency list. The exact dissertation experiment environment is described in the dissertation text.
<!-- 中文注释：requirements.txt 是基础依赖列表，论文正文记录了更精确的实验环境。 -->

## Data Preparation
<!-- 中文注释：以下命令对应项目中真实存在的脚本和参数。 -->

Run the preprocessing steps from the repository root:

```bash
python scripts/download_main_ffpp.py
python scripts/scan_videos.py
python scripts/extract_frames.py --every-n-frames 10 --max-frames-per-video 15
python scripts/extract_faces.py
python scripts/make_splits.py --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --seed 42
python scripts/summarise_splits.py
```

`scripts/scan_videos.py` scans local videos and writes `data/splits/video_inventory.csv`.
<!-- 中文注释：scan_videos.py 负责生成视频清单。 -->

`scripts/extract_frames.py` reads the video inventory, extracts frames, and writes `data/splits/frame_metadata.csv`. The command above keeps at most 15 frames per video.
<!-- 中文注释：extract_frames.py 从视频中抽帧，并记录帧级元数据。 -->

`scripts/extract_faces.py` detects the largest face in each frame, writes cropped faces under `data/processed/faces/`, and writes `data/splits/face_metadata.csv`.
<!-- 中文注释：extract_faces.py 使用 OpenCV Haar cascade 裁剪人脸。 -->

`scripts/make_splits.py` creates `train.csv`, `val.csv`, and `test.csv` by video-level grouping.
<!-- 中文注释：make_splits.py 按 video_id 分组划分数据。 -->

## Model Training
<!-- 中文注释：下面是三个模型的训练命令。 -->

Train the spatial model:

```bash
python train_spatial.py --epochs 10 --batch-size 32 --learning-rate 1e-4
```

Train the frequency model:

```bash
python train_frequency.py --epochs 10 --batch-size 32 --learning-rate 1e-4 --image-size 224 --seed 42
```

Train the dual-stream model:

```bash
python train_dual_stream.py --epochs 10 --batch-size 32 --learning-rate 1e-4 --seed 42
```

All three training scripts use `data/splits/train.csv`, `data/splits/val.csv`, and `data/splits/test.csv` by default. They support `--train-csv`, `--val-csv`, `--test-csv`, `--epochs`, `--batch-size`, `--learning-rate`, `--num-workers`, `--checkpoint-dir`, and `--figure-dir`.
<!-- 中文注释：三个训练脚本默认读取 data/splits 下的三个划分文件。 -->

Additional model-specific parameters:

- `train_spatial.py`: supports `--no-pretrained`.
- `train_frequency.py`: supports `--image-size` and `--seed`.
- `train_dual_stream.py`: supports `--seed`, `--no-pretrained`, and `--freeze-spatial-backbone`.
<!-- 中文注释：不要使用代码中不存在的参数。 -->

## Models
<!-- 中文注释：这里简要说明三个模型的真实实现。 -->

The spatial model is implemented in `src/models/spatial_model.py`. It uses a ResNet18 backbone and replaces the final fully connected layer with a single-logit binary classifier.
<!-- 中文注释：空间域模型是 ResNet18 二分类模型。 -->

The frequency model is implemented in `src/models/frequency_model.py`. It uses a lightweight CNN over a single-channel DCT-based frequency representation.
<!-- 中文注释：频域模型读取 DCT 频谱输入。 -->

The dual-stream model is implemented in `src/models/dual_stream_model.py`. It combines a ResNet18 spatial branch with a lightweight frequency encoder and a fusion head.
<!-- 中文注释：双流模型融合空间特征和频域特征。 -->

## Checkpoints
<!-- 中文注释：这里说明模型权重如何保存和加载。 -->

The training code saves the best checkpoint according to validation ROC-AUC. The checkpoint files are:

```text
outputs/checkpoints/best_spatial_model.pt
outputs/checkpoints/best_frequency_model.pt
outputs/checkpoints/best_dual_stream_model.pt
```

There is no separate checkpoint-only evaluation script. Each training entry point trains the model, reloads the best checkpoint, and then exports validation and test predictions.
<!-- 中文注释：项目没有单独的 checkpoint evaluation 脚本，训练脚本内部会重新加载最佳权重。 -->

Checkpoints are saved with `torch.save` and contain `epoch`, `model_state_dict`, `optimizer_state_dict`, and `val_metrics`. The same model architecture must be created before loading a checkpoint. The loading pattern is:

```python
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
```

The checkpoint path is built from `--checkpoint-dir` and the model-specific checkpoint filename.
<!-- 中文注释：加载 checkpoint 时必须先创建对应模型结构，再加载 model_state_dict。 -->

## Prediction Files
<!-- 中文注释：训练和融合脚本会保存预测 CSV 文件。 -->

The training scripts save validation and test predictions with these columns:

```text
face_path,true_label,predicted_score,predicted_label
```

The prediction files are:

```text
outputs/val_predictions_spatial.csv
outputs/test_predictions_spatial.csv
outputs/val_predictions_frequency.csv
outputs/test_predictions_frequency.csv
outputs/val_predictions_dual_stream.csv
outputs/test_predictions_dual_stream.csv
outputs/val_predictions_late_fusion.csv
outputs/test_predictions_late_fusion.csv
```

These files allow later analysis scripts to run without repeating neural network training or inference.
<!-- 中文注释：保存预测 CSV 后，可以直接复现实验分析。 -->

## Late Fusion
<!-- 中文注释：后期融合使用空间域和频域预测 CSV。 -->

Run late fusion with:

```bash
python scripts/late_fusion.py
```

The script reads:

```text
outputs/val_predictions_spatial.csv
outputs/test_predictions_spatial.csv
outputs/val_predictions_frequency.csv
outputs/test_predictions_frequency.csv
```

It searches alpha values from 0.00 to 1.00 in steps of 0.01. It saves:

```text
outputs/late_fusion_results.txt
outputs/val_predictions_late_fusion.csv
outputs/test_predictions_late_fusion.csv
```

The selected fused predictions use the alpha that gives the best validation F1.
<!-- 中文注释：late_fusion.py 在验证集上搜索 alpha，并导出融合后的验证集和测试集预测。 -->

## Analysis
<!-- 中文注释：下面是当前项目主要分析脚本的真实命令。 -->

Threshold tuning for late fusion:

```bash
python scripts/tune_threshold_and_evaluate.py --val-csv outputs/val_predictions_late_fusion.csv --test-csv outputs/test_predictions_late_fusion.csv
```

Per-manipulation frame-level analysis:

```bash
python scripts/analyse_predictions.py --prediction-csv outputs/test_predictions_spatial.csv
python scripts/analyse_predictions.py --prediction-csv outputs/test_predictions_frequency.csv
python scripts/analyse_predictions.py --prediction-csv outputs/test_predictions_late_fusion.csv
```

Video-level analysis:

```bash
python scripts/video_level_eval.py --prediction-csv outputs/test_predictions_spatial.csv
python scripts/video_level_eval.py --prediction-csv outputs/test_predictions_frequency.csv
python scripts/video_level_eval.py --prediction-csv outputs/test_predictions_late_fusion.csv
```

Final model comparison and ROC curves:

```bash
python scripts/final_result_summary.py
python scripts/plot_roc_curves.py
```

Video-level metrics are computed by grouping frame-level predictions by `video_id`, averaging `predicted_score`, and applying a threshold of 0.5.
<!-- 中文注释：视频级指标通过同一 video_id 下的帧级分数均值得到。 -->

## Main Outputs
<!-- 中文注释：这里列出项目当前主要输出文件。 -->

Checkpoints:

```text
outputs/checkpoints/best_spatial_model.pt
outputs/checkpoints/best_frequency_model.pt
outputs/checkpoints/best_dual_stream_model.pt
```

Metrics and result files:

```text
outputs/split_summary.csv
outputs/late_fusion_results.txt
outputs/threshold_tuning_spatial.csv
outputs/threshold_tuning_frequency.csv
outputs/threshold_tuning_late_fusion.csv
outputs/per_manipulation_metrics_spatial.csv
outputs/per_manipulation_metrics_frequency.csv
outputs/per_manipulation_metrics_late_fusion.csv
outputs/video_level_predictions_spatial.csv
outputs/video_level_predictions_frequency.csv
outputs/video_level_predictions_late_fusion.csv
outputs/video_level_metrics_spatial.csv
outputs/video_level_metrics_frequency.csv
outputs/video_level_metrics_late_fusion.csv
outputs/final_model_comparison.csv
```

Figures:

```text
outputs/figures/test_confusion_matrix_spatial.png
outputs/figures/test_confusion_matrix_frequency.png
outputs/figures/test_confusion_matrix_dual_stream.png
outputs/figures/training_curves_spatial.png
outputs/figures/training_curves_frequency.png
outputs/figures/training_curves_dual_stream.png
outputs/figures/roc_curves_frame_level.png
outputs/figures/roc_curves_video_level.png
```

Selected final files are also stored in `final_results/`.
<!-- 中文注释：final_results 保存论文写作使用的精选结果文件。 -->

## Reproducibility Notes
<!-- 中文注释：这里说明项目中的随机种子和复现要点。 -->

- `scripts/make_splits.py` uses seed 42 by default.
- `train_spatial.py` fixes the seed to 42 in code.
- `train_frequency.py` exposes `--seed`, with default value 42.
- `train_dual_stream.py` exposes `--seed`, with default value 42.
- The frequency and dual-stream training scripts set Python, NumPy, PyTorch, and cuDNN deterministic settings.
- The spatial training script sets Python, NumPy, and PyTorch seeds.

Saved prediction CSV files are the main reproducibility artifacts for downstream analysis. They allow threshold tuning, late fusion analysis, per-manipulation metrics, video-level metrics, final comparison tables, and ROC curves to be regenerated.
<!-- 中文注释：预测 CSV 是后续分析复现的关键文件。 -->

## Notes
<!-- 中文注释：补充说明非主流程脚本和目录。 -->

`scripts/tune_threshold.py` exists, but its default input files are `outputs/val_predictions.csv` and `outputs/test_predictions.csv`. The current project uses model-specific prediction files, so `scripts/tune_threshold_and_evaluate.py` is the threshold tuning script used for the current outputs.
<!-- 中文注释：旧阈值脚本保留在项目中，但当前结果使用新的 tune_threshold_and_evaluate.py。 -->

`backup_pilot/` contains pilot-stage backup data and outputs. It is not required for the main reproduction workflow.
<!-- 中文注释：backup_pilot 是早期备份，不是主实验流程。 -->
