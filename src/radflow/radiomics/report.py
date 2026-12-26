# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""评估图形、混淆矩阵计数表与临床基线表。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from radflow.core.config import ProjectConfig
from radflow.core.output_layout import output_path, prepare_output_dir
from radflow.core.errors import ModelingError

_DATASET_TITLES = {"train": "Training Set", "valid": "Validation Set"}
_MODEL_COLORS = {
    "LR": "#1f77b4",
    "SVM": "#d62728",
    "KNN": "#2ca02c",
    "RandomForest": "#9467bd",
    "ExtraTrees": "#8c564b",
    "XGBoost": "#ff7f0e",
    "LightGBM": "#17becf",
    "MLP": "#e377c2",
}
_DEFAULT_FIGURES = (
    "roc",
    "roc_summary",
    "confusion_matrix",
    "calibration",
    "dca",
    "baseline_table",
)


@dataclass(frozen=True)
class EvaluationArtifacts:
    """一轮评估产物的路径与高 AUC 警告。"""

    figures_dir: Path
    figure_paths: tuple[Path, ...]
    counts_path: Path | None
    baseline_path: Path | None
    warnings: tuple[str, ...]


def _read_csv(path: Path, required: set[str], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise ModelingError("E6003", f"{label}不存在: {path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001 - 统一转为中文业务错误
        raise ModelingError("E6003", f"无法读取{label} {path.name}: {exc}") from exc
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ModelingError(
            "E6003",
            f"{label}缺少必要列: {', '.join(missing)}；请重新执行 train",
        )
    return frame


def _dataset_title(dataset: str) -> str:
    return _DATASET_TITLES.get(dataset, dataset)


def _model_color(model: str) -> str:
    return _MODEL_COLORS.get(model, "#333333")


def _configure_times_new_roman() -> None:
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except Exception as exc:  # noqa: BLE001 - 字体缺失统一给出操作提示
        raise ModelingError(
            "E6004",
            "未找到 Times New Roman 字体，无法生成全英文评估图；"
            "请安装该字体并重启终端后重试，程序不会自动改用其他字体",
        ) from exc
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "axes.unicode_minus": False,
    })


def _save_figure(fig, path: Path, dpi: int) -> None:
    try:
        fig.tight_layout()
        fig.savefig(
            path,
            dpi=dpi,
            format="png",
            bbox_inches="tight",
            metadata={"Software": "radflow"},
        )
    finally:
        plt.close(fig)


def _validate_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    predictions = frame.copy()
    if "dataset" not in predictions.columns and "split" in predictions.columns:
        predictions = predictions.rename(columns={"split": "dataset"})
    required = {
        "model", "ID", "label", "dataset", "probability", "threshold",
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ModelingError(
            "E6003",
            f"病例预测明细缺少必要列: {', '.join(missing)}；请重新执行 train",
        )

    predictions["ID"] = predictions["ID"].astype(str)
    for column in ("label", "probability", "threshold"):
        predictions[column] = pd.to_numeric(predictions[column], errors="coerce")
    if predictions[["label", "probability", "threshold"]].isna().any().any():
        raise ModelingError("E6003", "病例预测明细存在空值或非数值，无法绘图")
    if not predictions["label"].isin([0, 1]).all():
        raise ModelingError("E6003", "病例预测明细的 label 只允许 0/1")
    if (
        (predictions["probability"] < 0)
        | (predictions["probability"] > 1)
        | ~np.isfinite(predictions["probability"])
    ).any():
        raise ModelingError("E6003", "预测概率必须是有限值且位于 [0, 1]")
    for model, group in predictions.groupby("model", sort=False):
        thresholds = group["threshold"].nunique(dropna=False)
        if thresholds != 1:
            raise ModelingError(
                "E6003",
                f"模型 {model} 的病例预测中存在多个阈值；训练集与验证集必须共用训练集阈值",
            )
        for dataset, subset in group.groupby("dataset", sort=False):
            if subset["ID"].duplicated().any():
                duplicated = subset.loc[subset["ID"].duplicated(), "ID"].iloc[0]
                raise ModelingError(
                    "E6003",
                    f"模型 {model} 的 {dataset} 预测中病例 {duplicated} 重复出现",
                )
    return predictions


def _metric_row(
    metrics: pd.DataFrame,
    model: str,
    dataset: str,
) -> pd.Series:
    selected = metrics.loc[
        (metrics["model"].astype(str) == model)
        & (metrics["dataset"].astype(str) == dataset)
    ]
    if len(selected) != 1:
        raise ModelingError(
            "E6003",
            f"model_metrics.csv 中 {model}/{dataset} 应有且仅有一行，实际为 {len(selected)} 行",
        )
    return selected.iloc[0]


def _subset(predictions: pd.DataFrame, model: str, dataset: str) -> pd.DataFrame:
    subset = predictions.loc[
        (predictions["model"].astype(str) == model)
        & (predictions["dataset"].astype(str) == dataset)
    ].copy()
    if subset.empty:
        raise ModelingError("E6003", f"缺少 {model}/{dataset} 的病例预测")
    labels = subset["label"].to_numpy(dtype=int)
    if len(np.unique(labels)) != 2:
        raise ModelingError(
            "E6003",
            f"{model}/{dataset} 必须同时包含阴性和阳性病例才能生成评估图",
        )
    return subset


def _check_auc_consistency(metric: pd.Series, y_true: np.ndarray, probability: np.ndarray) -> None:
    if "auc" not in metric.index:
        return
    recorded = float(metric["auc"])
    computed = float(roc_auc_score(y_true, probability))
    if not np.isclose(recorded, computed, atol=1e-6, rtol=0):
        raise ModelingError(
            "E6003",
            f"指标表 AUC={recorded:.9f} 与预测明细计算值 {computed:.9f} 不一致；"
            "请重新执行 train，避免混用不同轮次产物",
        )


def _plot_roc(
    path: Path,
    model: str,
    dataset: str,
    subset: pd.DataFrame,
    metric: pd.Series,
    dpi: int,
) -> None:
    y_true = subset["label"].to_numpy(dtype=int)
    probability = subset["probability"].to_numpy(dtype=float)
    fpr, tpr, _ = roc_curve(y_true, probability)
    roc_auc = float(metric.get("auc", auc(fpr, tpr)))
    ci_low = metric.get("auc_ci_lower")
    ci_high = metric.get("auc_ci_upper")
    if ci_low is not None and ci_high is not None and pd.notna(ci_low) and pd.notna(ci_high):
        legend = f"AUC = {roc_auc:.3f} (95% CI {float(ci_low):.3f}-{float(ci_high):.3f})"
    else:
        legend = f"AUC = {roc_auc:.3f}"

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.plot(fpr, tpr, color=_model_color(model), lw=2.2, label=legend)
    ax.plot([0, 1], [0, 1], color="#777777", lw=1.1, ls="--", label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model} ROC - {_dataset_title(dataset)}")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.18)
    _save_figure(fig, path, dpi)


def _plot_roc_summary(
    path: Path,
    dataset: str,
    subsets: dict[str, pd.DataFrame],
    metrics: dict[str, pd.Series],
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for model, subset in subsets.items():
        y_true = subset["label"].to_numpy(dtype=int)
        probability = subset["probability"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y_true, probability)
        roc_auc = float(metrics[model].get("auc", roc_auc_score(y_true, probability)))
        ax.plot(
            fpr,
            tpr,
            color=_model_color(model),
            lw=2.2,
            label=f"{model} (AUC = {roc_auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#777777", lw=1.1, ls="--", label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Comparison - {_dataset_title(dataset)}")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.18)
    _save_figure(fig, path, dpi)


def _confusion_counts(
    subset: pd.DataFrame,
    threshold: float,
) -> tuple[int, int, int, int]:
    y_true = subset["label"].to_numpy(dtype=int)
    probability = subset["probability"].to_numpy(dtype=float)
    y_pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def _plot_confusion_matrix(
    path: Path,
    model: str,
    dataset: str,
    counts: tuple[int, int, int, int],
    dpi: int,
) -> None:
    tn, fp, fn, tp = counts
    matrix = np.asarray([[tn, fp], [fn, tp]], dtype=float)
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix),
        where=row_totals != 0,
    )

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for row in range(2):
        for column in range(2):
            value = normalized[row, column]
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.55 else "#222222",
                fontsize=13,
            )
    ax.set_xticks([0, 1], labels=["Negative", "Positive"])
    ax.set_yticks([0, 1], labels=["Negative", "Positive"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{model} Confusion Matrix - {_dataset_title(dataset)}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _save_figure(fig, path, dpi)


def _plot_calibration(
    path: Path,
    model: str,
    dataset: str,
    subset: pd.DataFrame,
    bins: int,
    dpi: int,
) -> None:
    y_true = subset["label"].to_numpy(dtype=int)
    probability = subset["probability"].to_numpy(dtype=float)
    try:
        observed, predicted = calibration_curve(
            y_true,
            probability,
            n_bins=bins,
            strategy="uniform",
        )
    except Exception as exc:  # noqa: BLE001 - 转为可操作错误
        raise ModelingError(
            "E6003",
            f"{model}/{dataset} 校准曲线无法计算: {exc}",
        ) from exc

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.plot([0, 1], [0, 1], color="#777777", ls="--", lw=1.1, label="Ideal")
    ax.plot(
        predicted,
        observed,
        color=_model_color(model),
        marker="o",
        lw=2.0,
        label=model,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title(f"{model} Calibration - {_dataset_title(dataset)}")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.18)
    _save_figure(fig, path, dpi)


def _dca_net_benefit(y_true: np.ndarray, probability: np.ndarray, thresholds: np.ndarray):
    n = len(y_true)
    benefit = []
    for threshold in thresholds:
        selected = probability >= threshold
        tp = int(np.sum(selected & (y_true == 1)))
        fp = int(np.sum(selected & (y_true == 0)))
        benefit.append(tp / n - (fp / n) * threshold / (1 - threshold))
    return np.asarray(benefit, dtype=float)


def _plot_dca(
    path: Path,
    model: str,
    dataset: str,
    subset: pd.DataFrame,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
    dpi: int,
) -> None:
    y_true = subset["label"].to_numpy(dtype=int)
    probability = subset["probability"].to_numpy(dtype=float)
    intervals = max(1, int(round((threshold_max - threshold_min) / threshold_step)))
    thresholds = np.linspace(threshold_min, threshold_max, intervals + 1)
    model_benefit = _dca_net_benefit(y_true, probability, thresholds)
    prevalence = float(np.mean(y_true == 1))
    all_benefit = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot(thresholds, model_benefit, color=_model_color(model), lw=2.2, label=model)
    ax.plot(thresholds, all_benefit, color="#555555", lw=1.4, ls="--", label="Treat all")
    ax.axhline(0, color="#777777", lw=1.1, ls=":", label="Treat none")
    upper_values = np.concatenate([model_benefit, all_benefit, np.asarray([0.0])])
    finite_upper = upper_values[np.isfinite(upper_values)]
    upper = max(0.05, float(np.max(finite_upper)) * 1.15) if finite_upper.size else 0.05
    ax.set_xlim(threshold_min, threshold_max)
    ax.set_ylim(-0.05, upper)
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title(f"{model} Decision Curve - {_dataset_title(dataset)}")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(alpha=0.18)
    _save_figure(fig, path, dpi)


def _is_missing(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype("string").str.strip().eq("").fillna(False)


def _category_text(value) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _p_value_text(value: float) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(numeric):
        return ""
    if numeric < 0.001:
        return "<0.001"
    return f"{numeric:.6f}"


def _welch_p(left: pd.Series, right: pd.Series) -> float:
    left_values = pd.to_numeric(left, errors="coerce").dropna().to_numpy(dtype=float)
    right_values = pd.to_numeric(right, errors="coerce").dropna().to_numpy(dtype=float)
    if len(left_values) < 2 or len(right_values) < 2:
        return float("nan")
    result = ttest_ind(left_values, right_values, equal_var=False, nan_policy="omit")
    return float(result.pvalue)


def _chi_square_p(frame: pd.DataFrame, column: str, group_column: str) -> float:
    categories = frame[column].map(_category_text)
    groups = frame[group_column]
    valid = categories.notna() & groups.notna()
    table = pd.crosstab(categories.loc[valid], groups.loc[valid])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return float("nan")
    return float(chi2_contingency(table, correction=False)[1])


def build_baseline_table(
    predictions: pd.DataFrame,
    clinical: pd.DataFrame | None,
    *,
    id_column: str = "ID",
    label_column: str = "label",
    group_column: str | None = None,
    continuous_columns: tuple[str, ...] | list[str] = (),
) -> pd.DataFrame:
    """生成 stats.csv 结构的基线表，并输出标签内及 train/valid 间 P 值。"""
    if "dataset" not in predictions.columns and "split" in predictions.columns:
        predictions = predictions.rename(columns={"split": "dataset"})
    required = {"model", "ID", "label", "dataset"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ModelingError("E6003", f"基线表所需预测明细缺少列: {', '.join(missing)}")

    first_model = str(predictions["model"].iloc[0])
    cohort = predictions.loc[predictions["model"].astype(str) == first_model].copy()
    cohort["ID"] = cohort["ID"].astype(str)
    cohort["label"] = pd.to_numeric(cohort["label"], errors="coerce").astype("Int64")
    if cohort["ID"].duplicated().any():
        duplicated = cohort.loc[cohort["ID"].duplicated(), "ID"].iloc[0]
        raise ModelingError("E6003", f"基线表病例 {duplicated} 在同一模型中重复出现")
    if set(cohort["dataset"].astype(str)) != {"train", "valid"}:
        raise ModelingError("E6003", "基线表需要同时包含 train 与 valid 病例")

    columns = [
        "feature_name",
        "train-label=ALL",
        "train-label=0",
        "train-label=1",
        "pvalue",
        "valid-label=ALL",
        "valid-label=0",
        "valid-label=1",
        "pvalue.1",
        "between_pvalue",
    ]
    train_cohort = cohort.loc[cohort["dataset"].astype(str) == "train"]
    valid_cohort = cohort.loc[cohort["dataset"].astype(str) == "valid"]

    if clinical is None:
        train_n0 = int((train_cohort["label"] == 0).sum())
        train_n1 = int((train_cohort["label"] == 1).sum())
        valid_n0 = int((valid_cohort["label"] == 0).sum())
        valid_n1 = int((valid_cohort["label"] == 1).sum())
        row = {
            "feature_name": "Patients",
            "train-label=ALL": str(len(train_cohort)),
            "train-label=0": str(train_n0),
            "train-label=1": str(train_n1),
            "pvalue": "",
            "valid-label=ALL": str(len(valid_cohort)),
            "valid-label=0": str(valid_n0),
            "valid-label=1": str(valid_n1),
            "pvalue.1": "",
            "between_pvalue": "",
        }
        return pd.DataFrame([row], columns=columns)

    if id_column not in clinical.columns:
        raise ModelingError("E6003", f"基线表缺少 ID 列 {id_column}")
    clinical_frame = clinical.copy()
    clinical_frame[id_column] = clinical_frame[id_column].astype(str)
    if clinical_frame[id_column].duplicated().any():
        duplicated = clinical_frame.loc[clinical_frame[id_column].duplicated(), id_column].iloc[0]
        raise ModelingError("E6003", f"临床基线表 ID {duplicated} 重复")

    merged = cohort.merge(
        clinical_frame,
        left_on="ID",
        right_on=id_column,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    missing_ids = merged.loc[merged[id_column].isna(), "ID"].astype(str).tolist()
    if missing_ids:
        preview = ", ".join(missing_ids[:10])
        suffix = " ..." if len(missing_ids) > 10 else ""
        raise ModelingError(
            "E6003",
            f"临床基线表缺少 {len(missing_ids)} 个本轮病例: {preview}{suffix}",
        )

    excluded = {id_column, label_column, "split", "fold", "dataset"}
    if group_column:
        excluded.add(group_column)
    available = [column for column in clinical_frame.columns if column not in excluded]
    continuous_order = tuple(continuous_columns)
    continuous = set(continuous_order)
    missing_continuous = [column for column in continuous_order if column not in available]
    if missing_continuous:
        raise ModelingError(
            "E6003",
            f"基线连续变量在临床表中不存在或被保留列排除: {', '.join(missing_continuous)}",
        )

    train = merged.loc[merged["dataset"].astype(str) == "train"]
    valid = merged.loc[merged["dataset"].astype(str) == "valid"]
    rows: list[dict[str, str]] = []

    def new_row(feature_name: str) -> dict[str, str]:
        return {column: "" for column in columns} | {"feature_name": feature_name}

    def continuous_summary(frame: pd.DataFrame, column: str) -> str:
        values = pd.to_numeric(frame[column], errors="coerce").dropna().astype(float)
        if values.empty:
            return "NA"
        mean = float(values.mean())
        if len(values) < 2:
            return f"{mean:.2f}±NA"
        return f"{mean:.2f}±{float(values.std(ddof=1)):.2f}"

    def categorical_summary(frame: pd.DataFrame, column: str, category: str) -> str:
        total = len(frame)
        if total == 0:
            return "NA"
        count = int(sum(value == category for value in frame[column].map(_category_text)))
        return f"{count}({count / total * 100:.2f})"

    ordered_columns = [column for column in continuous_order if column in available]
    ordered_columns.extend(column for column in available if column not in continuous)

    for column in ordered_columns:
        missing_mask = _is_missing(merged[column])

        def append_missing_row() -> None:
            if not bool(missing_mask.any()):
                return
            missing_row = new_row("Missing")
            for prefix, frame in (("train", train), ("valid", valid)):
                for label_suffix, subset in (
                    ("ALL", frame),
                    ("0", frame.loc[frame["label"] == 0]),
                    ("1", frame.loc[frame["label"] == 1]),
                ):
                    count = int(_is_missing(subset[column]).sum())
                    total = len(subset)
                    missing_row[f"{prefix}-label={label_suffix}"] = (
                        f"{count}({count / total * 100:.2f})" if total else "NA"
                    )
            rows.append(missing_row)

        if column in continuous:
            numeric = pd.to_numeric(merged[column], errors="coerce")
            invalid = ~missing_mask & numeric.isna()
            if invalid.any():
                bad_id = merged.loc[invalid, "ID"].iloc[0]
                raise ModelingError(
                    "E6003",
                    f"连续变量 {column} 在病例 {bad_id} 上不是有效数值",
                )
            merged[column] = numeric
            train = merged.loc[merged["dataset"].astype(str) == "train"]
            valid = merged.loc[merged["dataset"].astype(str) == "valid"]

            row = new_row(column)
            for prefix, frame in (("train", train), ("valid", valid)):
                row[f"{prefix}-label=ALL"] = continuous_summary(frame, column)
                row[f"{prefix}-label=0"] = continuous_summary(
                    frame.loc[frame["label"] == 0], column
                )
                row[f"{prefix}-label=1"] = continuous_summary(
                    frame.loc[frame["label"] == 1], column
                )
            row["pvalue"] = _p_value_text(_welch_p(
                train.loc[train["label"] == 0, column],
                train.loc[train["label"] == 1, column],
            ))
            row["pvalue.1"] = _p_value_text(_welch_p(
                valid.loc[valid["label"] == 0, column],
                valid.loc[valid["label"] == 1, column],
            ))
            row["between_pvalue"] = _p_value_text(_welch_p(
                train[column], valid[column]
            ))
            rows.append(row)
            append_missing_row()
            continue

        categories = sorted({
            category
            for value in merged[column]
            if (category := _category_text(value)) is not None
        }, key=str.casefold)

        header = new_row(column)
        header["pvalue"] = _p_value_text(_chi_square_p(train, column, "label"))
        header["pvalue.1"] = _p_value_text(_chi_square_p(valid, column, "label"))
        header["between_pvalue"] = _p_value_text(_chi_square_p(merged, column, "dataset"))
        rows.append(header)

        for category in categories:
            row = new_row(category)
            for prefix, frame in (("train", train), ("valid", valid)):
                row[f"{prefix}-label=ALL"] = categorical_summary(frame, column, category)
                row[f"{prefix}-label=0"] = categorical_summary(
                    frame.loc[frame["label"] == 0], column, category
                )
                row[f"{prefix}-label=1"] = categorical_summary(
                    frame.loc[frame["label"] == 1], column, category
                )
            rows.append(row)
        append_missing_row()

    return pd.DataFrame(rows, columns=columns)


def generate_evaluation_artifacts(
    cfg: ProjectConfig,
    metrics_path: str | Path,
    predictions_path: str | Path,
    *,
    subdir: str = "",
    split_index: int | None = None,
) -> EvaluationArtifacts:
    """读取一轮指标和病例预测，生成配置启用的图表与基线表。"""
    settings = cfg.raw.get("report", {})
    figures_enabled = set(settings.get("figures", _DEFAULT_FIGURES))
    dpi = int(settings.get("figure_dpi", 300))
    bins = int(settings.get("calibration_bins", 6))
    dca_min = float(settings.get("dca_threshold_min", 0.01))
    dca_max = float(settings.get("dca_threshold_max", 0.99))
    dca_step = float(settings.get("dca_threshold_step", 0.01))
    if dpi <= 0 or bins < 2 or not (0 < dca_min < dca_max < 1) or dca_step <= 0:
        raise ModelingError("E6003", "report 图形参数不合法，请检查 report 配置")

    metrics = _read_csv(
        Path(metrics_path),
        {"model", "dataset", "auc", "auc_ci_lower", "auc_ci_upper"},
        "模型指标表",
    )
    predictions = _validate_predictions(_read_csv(
        Path(predictions_path),
        {"model", "ID", "label", "probability", "threshold"},
        "病例预测明细表",
    ))

    graph_keys = {"roc", "roc_summary", "confusion_matrix", "calibration", "dca"}
    if figures_enabled & graph_keys:
        _configure_times_new_roman()

    figures_dir = prepare_output_dir(cfg, "figures", subdir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_paths: list[Path] = []
    count_rows: list[dict] = []

    configured_models = cfg.raw.get("modeling", {}).get("models", ["LR", "SVM"])
    available_models = list(predictions["model"].astype(str).drop_duplicates())
    models = [model for model in configured_models if model in available_models]
    models.extend(model for model in available_models if model not in models)
    datasets = [dataset for dataset in ("train", "valid") if dataset in set(predictions["dataset"])]

    for dataset in datasets:
        summary_subsets: dict[str, pd.DataFrame] = {}
        summary_metrics: dict[str, pd.Series] = {}
        for model in models:
            subset = _subset(predictions, model, dataset)
            metric = _metric_row(metrics, model, dataset)
            _check_auc_consistency(
                metric,
                subset["label"].to_numpy(dtype=int),
                subset["probability"].to_numpy(dtype=float),
            )
            summary_subsets[model] = subset
            summary_metrics[model] = metric
            threshold = float(subset["threshold"].iloc[0])
            model_slug = model.lower()

            if "roc" in figures_enabled:
                path = figures_dir / f"roc_{model_slug}_{dataset}.png"
                _plot_roc(path, model, dataset, subset, metric, dpi)
                figure_paths.append(path)

            if "confusion_matrix" in figures_enabled:
                counts = _confusion_counts(subset, threshold)
                tn, fp, fn, tp = counts
                row = {
                    "model": model,
                    "dataset": dataset,
                    "true_negative": tn,
                    "false_positive": fp,
                    "false_negative": fn,
                    "true_positive": tp,
                }
                if split_index is not None:
                    row["split"] = int(split_index)
                count_rows.append(row)
                path = figures_dir / f"confusion_matrix_{model_slug}_{dataset}.png"
                _plot_confusion_matrix(path, model, dataset, counts, dpi)
                figure_paths.append(path)

            if "calibration" in figures_enabled:
                path = figures_dir / f"calibration_{model_slug}_{dataset}.png"
                _plot_calibration(path, model, dataset, subset, bins, dpi)
                figure_paths.append(path)

            if "dca" in figures_enabled:
                path = figures_dir / f"dca_{model_slug}_{dataset}.png"
                _plot_dca(
                    path, model, dataset, subset,
                    dca_min, dca_max, dca_step, dpi,
                )
                figure_paths.append(path)

        if "roc_summary" in figures_enabled and summary_subsets:
            path = figures_dir / f"roc_summary_{dataset}.png"
            _plot_roc_summary(path, dataset, summary_subsets, summary_metrics, dpi)
            figure_paths.append(path)

    counts_path: Path | None = None
    if "confusion_matrix" in figures_enabled and count_rows:
        counts_path = figures_dir / "confusion_matrix_counts.csv"
        counts = pd.DataFrame(count_rows)
        front = ["split"] if split_index is not None else []
        front.extend(["model", "dataset"])
        counts = counts[front + [c for c in counts.columns if c not in front]]
        counts.to_csv(
            counts_path,
            index=False,
            encoding="utf-8-sig",
            lineterminator="\n",
        )

    baseline_path: Path | None = None
    if "baseline_table" in figures_enabled:
        baseline_value = settings.get("baseline_csv")
        clinical = None
        if baseline_value:
            clinical_path = cfg.resolve(str(baseline_value))
            if not clinical_path.is_file():
                raise ModelingError("E6003", f"临床基线表不存在: {clinical_path}")
            try:
                clinical = pd.read_csv(clinical_path, encoding="utf-8-sig")
            except Exception as exc:  # noqa: BLE001
                raise ModelingError("E6003", f"无法读取临床基线表: {exc}") from exc
        baseline = build_baseline_table(
            predictions,
            clinical,
            id_column=str(cfg.raw.get("data", {}).get("id_column", "ID")),
            label_column=str(cfg.raw.get("data", {}).get("label_column", "label")),
            group_column=cfg.raw.get("data", {}).get("group_column"),
            continuous_columns=tuple(settings.get("baseline_continuous_columns", [])),
        )
        baseline_path = figures_dir / "baseline_table.csv"
        baseline.to_csv(
            baseline_path,
            index=False,
            encoding="utf-8-sig",
            lineterminator="\n",
        )

    warnings: list[str] = []
    if "auc" in metrics.columns:
        for row in metrics.itertuples(index=False):
            try:
                auc_value = float(getattr(row, "auc"))
            except (TypeError, ValueError):
                continue
            if auc_value > 0.99:
                model = getattr(row, "model", "unknown")
                dataset = getattr(row, "dataset", "unknown")
                warnings.append(
                    f"{model}/{dataset} AUC={auc_value:.6f}>0.99，"
                    "请核查数据泄漏、样本重复或标签错误"
                )

    return EvaluationArtifacts(
        figures_dir=figures_dir,
        figure_paths=tuple(figure_paths),
        counts_path=counts_path,
        baseline_path=baseline_path,
        warnings=tuple(warnings),
    )


def discover_report_targets(
    cfg: ProjectConfig,
    split: int | None = None,
) -> list[tuple[str, Path]]:
    """返回待制图的 (子目录, 指标表路径)；指定 split 时只返回该轮。"""
    metrics_root = output_path(cfg, "metrics")
    if split is not None:
        if split < 1:
            raise ModelingError("E6003", "--split 必须是正整数")
        subdir = f"split_{split}"
        path = metrics_root / subdir / "model_metrics.csv"
        if not path.is_file():
            raise ModelingError("E6003", f"指定轮次的模型指标表不存在: {path}")
        return [(subdir, path)]

    targets: list[tuple[str, Path]] = []
    for path in sorted(metrics_root.glob("split_*/model_metrics.csv")):
        targets.append((path.parent.name, path))
    root_metrics = metrics_root / "model_metrics.csv"
    if root_metrics.is_file():
        targets.append(("", root_metrics))
    if not targets:
        raise ModelingError(
            "E6003",
            f"未找到可用于报告的 model_metrics.csv: {metrics_root}；请先执行 train",
        )
    return targets
