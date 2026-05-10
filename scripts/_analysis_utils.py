from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


KNOWN_MANIPULATION_TYPES = [
    "original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]
FAKE_MANIPULATION_TYPES = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]
METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "balanced_accuracy",
]


def read_csv_or_raise(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 文件不存在: {csv_path.as_posix()}")

    try:
        return pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV 文件为空或缺少表头: {csv_path.as_posix()}") from exc


def is_missing(value: object) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip() == ""


def canonicalize_manipulation_type(value: object) -> str:
    text = str(value).strip()
    if not text:
        return text

    mapping = {item.lower(): item for item in KNOWN_MANIPULATION_TYPES}
    return mapping.get(text.lower(), text)


def infer_path_metadata(face_path: object) -> tuple[str, str]:
    normalized_path = str(face_path).strip().replace("\\", "/")
    if not normalized_path:
        raise ValueError("face_path 为空，无法推断 manipulation_type 和 video_id。")

    parts = [part for part in normalized_path.split("/") if part]
    faces_indexes = [index for index, part in enumerate(parts) if part.lower() == "faces"]
    if not faces_indexes:
        raise ValueError(
            f"face_path 不包含 faces 目录，无法按约定解析: {normalized_path}"
        )

    faces_index = faces_indexes[-1]
    if faces_index + 2 >= len(parts):
        raise ValueError(
            "face_path 格式不符合 .../faces/<manipulation_type>/<video_name>/<frame>.jpg: "
            f"{normalized_path}"
        )

    manipulation_type = canonicalize_manipulation_type(parts[faces_index + 1])
    video_name = parts[faces_index + 2].strip()
    if not manipulation_type or not video_name:
        raise ValueError(f"face_path 解析结果为空: {normalized_path}")

    return manipulation_type, f"{manipulation_type}__{video_name}"


def infer_label_from_manipulation(manipulation_type: object) -> str:
    normalized = canonicalize_manipulation_type(manipulation_type)
    return "real" if normalized.lower() == "original" else "fake"


def normalize_binary_label(value: object, field_name: str, csv_path: Path) -> str:
    if isinstance(value, (int, float)) and not pd.isna(value):
        numeric_value = float(value)
        if numeric_value == 0.0:
            return "real"
        if numeric_value == 1.0:
            return "fake"

    text = str(value).strip().lower()
    if text in {"real", "0", "0.0"}:
        return "real"
    if text in {"fake", "1", "1.0"}:
        return "fake"
    raise ValueError(
        f"{csv_path.as_posix()} 中的 {field_name} 存在不支持的值: {value}"
    )


def label_to_int(label: str) -> int:
    return 0 if label == "real" else 1


def add_path_metadata_columns(df: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    if "face_path" not in df.columns:
        raise ValueError(f"{csv_path.as_posix()} 缺少必要列: face_path")

    inferred_rows = [infer_path_metadata(face_path) for face_path in df["face_path"].tolist()]
    inferred_df = pd.DataFrame(
        inferred_rows,
        columns=["_inferred_manipulation_type", "_inferred_video_id"],
        index=df.index,
    )
    result = df.copy()

    if "manipulation_type" not in result.columns:
        result["manipulation_type"] = inferred_df["_inferred_manipulation_type"]
    else:
        result["manipulation_type"] = result["manipulation_type"].map(
            lambda value: "" if is_missing(value) else canonicalize_manipulation_type(value)
        )
        missing_mask = result["manipulation_type"].map(is_missing)
        result.loc[missing_mask, "manipulation_type"] = inferred_df.loc[
            missing_mask, "_inferred_manipulation_type"
        ]
        result["manipulation_type"] = result["manipulation_type"].map(canonicalize_manipulation_type)

    if "video_id" not in result.columns:
        result["video_id"] = inferred_df["_inferred_video_id"]
    else:
        missing_mask = result["video_id"].map(is_missing)
        result.loc[missing_mask, "video_id"] = inferred_df.loc[missing_mask, "_inferred_video_id"]
        result["video_id"] = result["video_id"].map(lambda value: str(value).strip())

    return result


def build_normalized_label_series(
    df: pd.DataFrame,
    csv_path: Path,
    candidate_columns: list[str],
) -> pd.Series:
    label_series = pd.Series(index=df.index, dtype="object")
    for column_name in candidate_columns:
        if column_name not in df.columns:
            continue

        column_values = df[column_name]
        fill_mask = label_series.map(is_missing) | label_series.isna()
        source_mask = ~column_values.map(is_missing)
        selected_mask = fill_mask & source_mask
        label_series.loc[selected_mask] = column_values.loc[selected_mask]

    inferred_labels = df["manipulation_type"].map(infer_label_from_manipulation)
    missing_mask = label_series.map(is_missing) | label_series.isna()
    label_series.loc[missing_mask] = inferred_labels.loc[missing_mask]

    return label_series.map(lambda value: normalize_binary_label(value, "label", csv_path))


def load_split_dataframe(csv_path: Path) -> pd.DataFrame:
    df = read_csv_or_raise(csv_path)
    df = add_path_metadata_columns(df, csv_path)
    df["label"] = build_normalized_label_series(df, csv_path, ["label", "true_label"])
    df["label_int"] = df["label"].map(label_to_int)
    return df


def load_prediction_dataframe(csv_path: Path) -> pd.DataFrame:
    df = read_csv_or_raise(csv_path)
    required_columns = {"face_path", "predicted_score"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(
            f"{csv_path.as_posix()} 缺少必要列: {', '.join(missing_columns)}"
        )

    df = add_path_metadata_columns(df, csv_path)
    df["true_label"] = build_normalized_label_series(df, csv_path, ["true_label", "label"])
    df["true_label_int"] = df["true_label"].map(label_to_int)

    predicted_score = pd.to_numeric(df["predicted_score"], errors="coerce")
    if predicted_score.isna().any():
        raise ValueError(
            f"{csv_path.as_posix()} 中的 predicted_score 存在空值或非数值内容。"
        )
    df["predicted_score"] = predicted_score.astype(float)

    if "predicted_label" not in df.columns:
        df["predicted_label"] = [
            "fake" if score >= 0.5 else "real" for score in df["predicted_score"]
        ]
    else:
        predicted_label_series = df["predicted_label"].copy()
        missing_mask = predicted_label_series.map(is_missing)
        inferred_labels = pd.Series(
            ["fake" if score >= 0.5 else "real" for score in df["predicted_score"]],
            index=df.index,
        )
        predicted_label_series.loc[missing_mask] = inferred_labels.loc[missing_mask]
        df["predicted_label"] = predicted_label_series.map(
            lambda value: normalize_binary_label(value, "predicted_label", csv_path)
        )

    df["predicted_label_int"] = df["predicted_label"].map(label_to_int)
    return df


def compute_binary_metrics(
    df: pd.DataFrame,
    true_label_column: str = "true_label_int",
    predicted_score_column: str = "predicted_score",
    predicted_label_column: str = "predicted_label_int",
    count_column_name: str = "num_samples",
) -> dict[str, float]:
    metrics: dict[str, float] = {
        count_column_name: float(len(df)),
        "num_real": float((df[true_label_column] == 0).sum()) if true_label_column in df else 0.0,
        "num_fake": float((df[true_label_column] == 1).sum()) if true_label_column in df else 0.0,
    }

    if df.empty:
        metrics.update({metric_name: math.nan for metric_name in METRIC_COLUMNS})
        return metrics

    y_true = df[true_label_column].astype(int)
    y_score = df[predicted_score_column].astype(float)
    y_pred = df[predicted_label_column].astype(int)

    if y_true.nunique() < 2:
        roc_auc = math.nan
    else:
        roc_auc = float(roc_auc_score(y_true, y_score))

    metrics.update(
        {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": roc_auc,
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        }
    )
    return metrics


def build_metrics_dataframe(
    rows: list[dict[str, object]],
    count_column_name: str,
) -> pd.DataFrame:
    ordered_columns = [
        "comparison",
        count_column_name,
        "num_real",
        "num_fake",
        *METRIC_COLUMNS,
    ]
    metrics_df = pd.DataFrame(rows)
    if metrics_df.empty:
        return pd.DataFrame(columns=ordered_columns)

    metrics_df = metrics_df[ordered_columns]
    metrics_df[count_column_name] = metrics_df[count_column_name].astype(int)
    metrics_df["num_real"] = metrics_df["num_real"].astype(int)
    metrics_df["num_fake"] = metrics_df["num_fake"].astype(int)
    return metrics_df


def format_table_for_print(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"
    return df.to_string(index=False)


def ensure_parent_dir(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)


def get_prediction_variant_name(prediction_csv: Path) -> str:
    stem = prediction_csv.stem
    for prefix in ("test_predictions_", "val_predictions_", "train_predictions_"):
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def aggregate_predictions_to_video_level(
    df: pd.DataFrame,
    csv_path: Path,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "video_id",
                "manipulation_type",
                "true_label",
                "true_label_int",
                "predicted_score",
                "predicted_label",
                "predicted_label_int",
                "num_frames",
            ]
        )

    rows: list[dict[str, object]] = []
    for video_id, group in df.groupby("video_id", sort=True):
        manipulation_types = group["manipulation_type"].dropna().unique().tolist()
        if len(manipulation_types) != 1:
            raise ValueError(
                f"{csv_path.as_posix()} 中 video_id={video_id} 对应多个 manipulation_type: "
                f"{manipulation_types}"
            )

        true_labels = group["true_label"].dropna().unique().tolist()
        if len(true_labels) != 1:
            raise ValueError(
                f"{csv_path.as_posix()} 中 video_id={video_id} 对应多个 true_label: {true_labels}"
            )

        predicted_score = float(group["predicted_score"].mean())
        predicted_label = "fake" if predicted_score >= 0.5 else "real"
        true_label = str(true_labels[0])

        rows.append(
            {
                "video_id": video_id,
                "manipulation_type": manipulation_types[0],
                "true_label": true_label,
                "true_label_int": label_to_int(true_label),
                "predicted_score": predicted_score,
                "predicted_label": predicted_label,
                "predicted_label_int": label_to_int(predicted_label),
                "num_frames": int(len(group)),
            }
        )

    return pd.DataFrame(rows)
