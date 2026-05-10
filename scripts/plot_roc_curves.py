from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

from _analysis_utils import (
    aggregate_predictions_to_video_level,
    ensure_parent_dir,
    get_prediction_variant_name,
    load_prediction_dataframe,
)


PREDICTION_CSVS = [
    Path("outputs/test_predictions_spatial.csv"),
    Path("outputs/test_predictions_frequency.csv"),
    Path("outputs/test_predictions_dual_stream.csv"),
    Path("outputs/test_predictions_late_fusion.csv"),
]
FRAME_OUTPUT_PNG = Path("outputs/figures/roc_curves_frame_level.png")
VIDEO_OUTPUT_PNG = Path("outputs/figures/roc_curves_video_level.png")
MODEL_DISPLAY_NAMES = {
    "spatial": "Spatial",
    "frequency": "Frequency",
    "dual_stream": "Dual Stream",
    "late_fusion": "Late Fusion",
}


def build_curve_rows(level: str) -> list[dict[str, object]]:
    curve_rows: list[dict[str, object]] = []

    for prediction_csv in PREDICTION_CSVS:
        frame_df = load_prediction_dataframe(prediction_csv)
        if level == "frame_level":
            eval_df = frame_df
        elif level == "video_level":
            eval_df = aggregate_predictions_to_video_level(frame_df, prediction_csv)
        else:
            raise ValueError(f"不支持的 level: {level}")

        if eval_df.empty:
            raise ValueError(f"{prediction_csv.as_posix()} 在 {level} 下为空，无法绘制 ROC。")

        y_true = eval_df["true_label_int"].astype(int)
        y_score = eval_df["predicted_score"].astype(float)
        if y_true.nunique() < 2:
            raise ValueError(
                f"{prediction_csv.as_posix()} 在 {level} 下只包含单一类别，无法绘制 ROC。"
            )

        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = float(roc_auc_score(y_true, y_score))
        model_name = get_prediction_variant_name(prediction_csv)

        curve_rows.append(
            {
                "model_name": model_name,
                "display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
                "fpr": fpr,
                "tpr": tpr,
                "roc_auc": roc_auc,
            }
        )

    return curve_rows


def plot_curves(curve_rows: list[dict[str, object]], title: str, output_png: Path) -> None:
    ensure_parent_dir(output_png)

    plt.figure(figsize=(8, 6))
    for row in curve_rows:
        plt.plot(
            row["fpr"],
            row["tpr"],
            linewidth=2.0,
            label=f"{row['display_name']} (AUC={row['roc_auc']:.3f})",
        )

    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="gray", label="Chance")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.grid(True, linestyle=":", linewidth=0.8, alpha=0.7)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()


def main() -> None:
    frame_curve_rows = build_curve_rows(level="frame_level")
    video_curve_rows = build_curve_rows(level="video_level")

    plot_curves(
        curve_rows=frame_curve_rows,
        title="Frame-Level ROC Curves",
        output_png=FRAME_OUTPUT_PNG,
    )
    plot_curves(
        curve_rows=video_curve_rows,
        title="Video-Level ROC Curves",
        output_png=VIDEO_OUTPUT_PNG,
    )

    print(f"Saved frame-level ROC curves to: {FRAME_OUTPUT_PNG.as_posix()}")
    print(f"Saved video-level ROC curves to: {VIDEO_OUTPUT_PNG.as_posix()}")


if __name__ == "__main__":
    main()
