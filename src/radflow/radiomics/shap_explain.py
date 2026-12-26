# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Standalone SHAP explanations for the model explicitly selected by the user."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from skops import io as skops_io

from radflow.core.config import ProjectConfig
from radflow.core.errors import ModelingError
from radflow.core.output_layout import output_path, prepare_output_dir
from radflow.radiomics.report import _configure_times_new_roman, _save_figure
from radflow.radiomics.select_features import ModelingDataset, load_modeling_dataset

_DATASET_TITLES = {"train": "Training Set", "valid": "Validation Set"}
_SUPPORTED_DATASETS = ("train", "valid")
_MODEL_NAMES = (
    "LR",
    "SVM",
    "KNN",
    "RandomForest",
    "ExtraTrees",
    "XGBoost",
    "LightGBM",
    "MLP",
)
_TREE_MODELS = {"RandomForest", "ExtraTrees", "XGBoost", "LightGBM"}


@dataclass(frozen=True)
class ShapArtifacts:
    """SHAP outputs for one data split."""

    model_name: str
    model_path: Path
    figure_paths: tuple[Path, ...]
    value_paths: tuple[Path, ...]
    importance_paths: tuple[Path, ...]
    sample_counts: dict[str, int]
    waterfall_path: Path | None


def _safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return token or "sample"


def _positive_class_index(model) -> int:
    classes = getattr(model, "classes_", np.asarray([0, 1]))
    try:
        class_values = [int(value) for value in classes]
    except (TypeError, ValueError) as exc:
        raise ModelingError("E6001", "SHAP 仅支持标签为 0/1 的二分类模型") from exc
    if len(class_values) != 2 or 1 not in class_values:
        raise ModelingError("E6001", "SHAP 仅支持标签为 0/1 的二分类模型")
    return class_values.index(1)


def _linear_model(model_name: str, model) -> bool:
    if model_name == "LR":
        return True
    return model_name == "SVM" and getattr(model, "kernel", None) == "linear"


def _kernel_explainer(model, background: np.ndarray, background_samples: int):
    """Use a summarized training background for non-tree, non-linear models."""
    count = min(int(background_samples), int(background.shape[0]))
    if count < background.shape[0]:
        background = shap.kmeans(background, count)
    return shap.KernelExplainer(model.predict_proba, background)


def compute_positive_class_shap(
    model,
    matrix: np.ndarray,
    model_name: str = "ExtraTrees",
    background: np.ndarray | None = None,
    background_samples: int = 20,
) -> tuple[np.ndarray, float]:
    """Return positive-class SHAP values and the corresponding base value."""
    if model_name not in _MODEL_NAMES:
        raise ModelingError("E6001", f"SHAP 不支持模型: {model_name}")
    positive_index = _positive_class_index(model)
    explainer = None

    try:
        if model_name in _TREE_MODELS:
            explainer = shap.TreeExplainer(model)
        elif _linear_model(model_name, model) and background is not None:
            try:
                explainer = shap.LinearExplainer(model, background)
            except Exception:  # noqa: BLE001 - 线性解释器不兼容时改用模型无关解释器
                explainer = None
        if explainer is None:
            if background is None:
                raise ModelingError(
                    "E6001", f"{model_name} 的 SHAP 计算需要训练集背景矩阵"
                )
            explainer = _kernel_explainer(model, background, background_samples)
        raw_values = explainer.shap_values(matrix)
    except ModelingError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一转为用户可读业务错误
        raise ModelingError("E6001", f"{model_name} SHAP 计算失败: {exc}") from exc

    if isinstance(raw_values, list):
        if len(raw_values) != 2:
            raise ModelingError("E6001", "SHAP 返回了无法识别的多分类值结构")
        values = np.asarray(raw_values[positive_index], dtype=float)
    else:
        array = np.asarray(raw_values, dtype=float)
        if array.ndim == 3:
            if array.shape[2] == 2:
                values = array[:, :, positive_index]
            elif array.shape[0] == 2:
                values = array[positive_index]
            else:
                raise ModelingError("E6001", f"SHAP 值维度无法识别: {array.shape}")
        elif array.ndim == 2:
            values = array
        else:
            raise ModelingError("E6001", f"SHAP 值维度无法识别: {array.shape}")

    if values.shape != matrix.shape:
        raise ModelingError(
            "E6001",
            f"SHAP 值形状 {values.shape} 与特征矩阵 {matrix.shape} 不一致",
        )
    if not np.isfinite(values).all():
        raise ModelingError("E6001", "SHAP 计算结果包含 NaN 或无穷值")

    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if expected.size == 1:
        base_value = float(expected[0])
    elif expected.size == 2:
        base_value = float(expected[positive_index])
    else:
        raise ModelingError("E6001", f"SHAP base value 维度无法识别: {expected.shape}")
    return values, base_value


def _model_matrix(
    dataset: ModelingDataset,
    subset: str,
    bundle: dict,
) -> tuple[np.ndarray, list[str], list[str]]:
    if subset not in _SUPPORTED_DATASETS:
        raise ModelingError("E6003", f"不支持的 SHAP 数据集: {subset}")
    frame = getattr(dataset, subset)
    input_features = [str(name) for name in bundle.get("input_features", [])]
    selected_features = [str(name) for name in bundle.get("selected_features", [])]
    scaler = bundle.get("scaler")
    if not input_features or not selected_features or scaler is None:
        raise ModelingError("E6001", "模型包缺少 scaler、input_features 或 selected_features")
    missing = sorted(set(input_features) - set(frame.columns))
    if missing:
        raise ModelingError("E6003", f"{subset} 数据集缺少模型输入特征: {missing[:10]}")
    try:
        raw = frame[input_features].to_numpy(dtype=float)
        scaled = np.asarray(scaler.transform(raw), dtype=float)
    except Exception as exc:  # noqa: BLE001 - 统一报告矩阵重建失败
        raise ModelingError(
            "E6003", f"无法重建 {subset} 数据集的标准化特征矩阵: {exc}"
        ) from exc
    if not np.isfinite(scaled).all():
        raise ModelingError("E6003", f"{subset} 标准化特征矩阵包含 NaN 或无穷值")

    input_index = {name: index for index, name in enumerate(input_features)}
    try:
        selected_indices = [input_index[name] for name in selected_features]
    except KeyError as exc:
        raise ModelingError("E6003", f"模型包入选特征不在 input_features 中: {exc}") from exc
    matrix = scaled[:, selected_indices]
    ids = frame["ID"].astype(str).tolist()
    return matrix, ids, selected_features


def _plot_beeswarm(
    values: np.ndarray,
    matrix: np.ndarray,
    feature_names: list[str],
    title: str,
    path: Path,
    dpi: int,
    max_display: int,
) -> None:
    _configure_times_new_roman()
    shap.summary_plot(
        values,
        matrix,
        feature_names=feature_names,
        plot_type="dot",
        max_display=max_display,
        show=False,
    )
    fig = plt.gcf()
    fig.suptitle(title, fontsize=12)
    _save_figure(fig, path, dpi)


def _plot_importance(
    importance: pd.DataFrame,
    title: str,
    path: Path,
    dpi: int,
    max_display: int,
) -> None:
    _configure_times_new_roman()
    top = importance.head(max_display).iloc[::-1]
    labels = top["feature"].astype(str).tolist()
    values = top["mean_abs_shap"].to_numpy(dtype=float)
    height = max(3.5, 0.34 * len(labels) + 1.4)
    fig, ax = plt.subplots(figsize=(8.0, height))
    ax.barh(np.arange(len(labels)), values, color="#4C72B0")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _save_figure(fig, path, dpi)


def _plot_waterfall(
    values: np.ndarray,
    base_value: float,
    matrix: np.ndarray,
    feature_names: list[str],
    sample_id: str,
    title: str,
    path: Path,
    dpi: int,
    max_display: int,
) -> None:
    _configure_times_new_roman()
    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=matrix,
        feature_names=feature_names,
    )
    ax = shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = ax.figure if ax is not None else plt.gcf()
    fig.suptitle(f"SHAP Waterfall - {title} - {sample_id}", fontsize=11, y=1.02)
    _save_figure(fig, path, dpi)


def generate_shap_artifacts(
    cfg: ProjectConfig,
    bundle: dict,
    dataset: ModelingDataset,
    subdir: str = "",
) -> ShapArtifacts:
    """Compute SHAP separately for train/valid and save tables and PNG figures."""
    settings = cfg.raw["shap"]
    model_name = str(bundle.get("model_name", ""))
    if model_name not in _MODEL_NAMES:
        raise ModelingError("E6001", f"模型包中的 SHAP 模型不受支持: {model_name}")
    configured_model = settings.get("model")
    if configured_model is not None and configured_model != model_name:
        raise ModelingError(
            "E6001",
            f"shap.model={configured_model} 与模型包中的 {model_name} 不一致",
        )
    model = bundle["model"]
    datasets = list(settings["datasets"])
    max_display = int(settings["max_display"])
    background_samples = int(settings.get("background_samples", 20))
    dpi = int(cfg.raw["report"]["figure_dpi"])
    save_values = bool(settings["save_values"])
    waterfall_dataset = settings.get("waterfall_dataset")
    waterfall_id = settings.get("waterfall_sample_id")

    if waterfall_id is not None:
        frame = getattr(dataset, waterfall_dataset)
        ids = frame["ID"].astype(str).tolist()
        if waterfall_id not in ids:
            raise ModelingError(
                "E6003",
                f"{waterfall_dataset} 数据集中找不到 waterfall_sample_id={waterfall_id}",
            )

    background = None
    if model_name not in _TREE_MODELS:
        background, _, _ = _model_matrix(dataset, "train", bundle)

    figures_dir = prepare_output_dir(cfg, "figures", subdir, "shap")
    metrics_dir = prepare_output_dir(cfg, "metrics", subdir)
    figure_paths: list[Path] = []
    value_paths: list[Path] = []
    importance_paths: list[Path] = []
    sample_counts: dict[str, int] = {}
    waterfall_path: Path | None = None
    model_slug = model_name.lower()
    model_title = f"{model_name}"

    for subset in datasets:
        matrix, ids, feature_names = _model_matrix(dataset, subset, bundle)
        values, base_value = compute_positive_class_shap(
            model,
            matrix,
            model_name=model_name,
            background=background,
            background_samples=background_samples,
        )
        sample_counts[subset] = len(ids)
        dataset_title = _DATASET_TITLES[subset]
        full_title = f"{model_title} - {dataset_title}"

        importance = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": np.mean(np.abs(values), axis=0),
        })
        importance = importance.sort_values(
            ["mean_abs_shap", "feature"], ascending=[False, True], kind="stable"
        ).reset_index(drop=True)
        importance.insert(0, "rank", np.arange(1, len(importance) + 1))
        importance_path = metrics_dir / f"shap_importance_{model_slug}_{subset}.csv"
        importance.to_csv(
            importance_path,
            index=False,
            encoding="utf-8-sig",
            lineterminator="\n",
        )
        importance_paths.append(importance_path)

        if save_values:
            value_frame = pd.DataFrame(values, columns=feature_names)
            value_frame.insert(0, "ID", ids)
            values_path = metrics_dir / f"shap_values_{model_slug}_{subset}.csv"
            value_frame.to_csv(
                values_path,
                index=False,
                encoding="utf-8-sig",
                lineterminator="\n",
            )
            value_paths.append(values_path)

        beeswarm_path = figures_dir / f"shap_{model_slug}_{subset}_beeswarm.png"
        _plot_beeswarm(
            values,
            matrix,
            feature_names,
            f"SHAP Beeswarm - {full_title}",
            beeswarm_path,
            dpi,
            max_display,
        )
        figure_paths.append(beeswarm_path)

        bar_path = figures_dir / f"shap_{model_slug}_{subset}_importance.png"
        _plot_importance(
            importance,
            f"SHAP Feature Importance - {full_title}",
            bar_path,
            dpi,
            max_display,
        )
        figure_paths.append(bar_path)

        if waterfall_id is not None and subset == waterfall_dataset:
            row_index = ids.index(waterfall_id)
            safe_id = _safe_token(waterfall_id)
            waterfall_path = figures_dir / (
                f"shap_{model_slug}_{subset}_waterfall_{safe_id}.png"
            )
            _plot_waterfall(
                values[row_index],
                base_value,
                matrix[row_index],
                feature_names,
                waterfall_id,
                full_title,
                waterfall_path,
                dpi,
                max_display,
            )
            figure_paths.append(waterfall_path)

    model_path = output_path(cfg, "models", subdir, f"{model_slug}_model.skops")
    return ShapArtifacts(
        model_name=model_name,
        model_path=model_path,
        figure_paths=tuple(figure_paths),
        value_paths=tuple(value_paths),
        importance_paths=tuple(importance_paths),
        sample_counts=sample_counts,
        waterfall_path=waterfall_path,
    )


def load_model_bundle(cfg: ProjectConfig, model_name: str, subdir: str = "") -> tuple[Path, dict]:
    """Load the selected existing model package without refitting anything."""
    if model_name not in _MODEL_NAMES:
        raise ModelingError("E6001", f"不支持的 SHAP 模型: {model_name}")
    model_slug = model_name.lower()
    model_path = output_path(cfg, "models", subdir, f"{model_slug}_model.skops")
    if not model_path.is_file():
        raise ModelingError(
            "E6001", f"{model_name} 模型包不存在: {model_path}；请先执行 train"
        )
    try:
        trusted = skops_io.get_untrusted_types(file=model_path)
        bundle = skops_io.load(model_path, trusted=trusted)
    except Exception as exc:  # noqa: BLE001 - 统一报告模型加载失败
        raise ModelingError("E6001", f"无法加载 {model_name} 模型包: {exc}") from exc
    if not isinstance(bundle, dict):
        raise ModelingError("E6001", f"{model_name} 模型包内容不是预期的字典结构")
    return model_path, bundle


def run_shap_for_split(cfg: ProjectConfig, clinical_path: Path, subdir: str = "") -> ShapArtifacts:
    """Reconstruct one split and explain the model explicitly chosen in YAML."""
    model_name = cfg.raw["shap"].get("model")
    if not model_name:
        raise ModelingError(
            "E6001", "shap.model 为 null；请在复核 AUC 后明确指定要解释的模型"
        )
    dataset = load_modeling_dataset(cfg, clinical_path=clinical_path)
    _, bundle = load_model_bundle(cfg, model_name, subdir=subdir)
    return generate_shap_artifacts(cfg, bundle, dataset, subdir=subdir)
