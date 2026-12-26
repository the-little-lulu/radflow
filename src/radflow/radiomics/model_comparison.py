# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""多个特征签名的独立筛选、差异化建模、指标汇总与成对 DeLong 比较。"""
from __future__ import annotations

import copy
import re
from copy import copy as copy_style
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import norm
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from radflow.core.config import ConfigError, ProjectConfig
from radflow.core.errors import ModelingError, SelectionError
from radflow.core.output_layout import prepare_output_dir
from radflow.radiomics.delong import delong_paired_test
from radflow.radiomics.modeling import ModelingResult, train_and_evaluate
from radflow.radiomics.report import _dca_net_benefit, _save_figure
from radflow.radiomics.select_features import (
    SelectionResult,
    load_modeling_dataset,
    run_selection,
)


METRIC_COLUMNS = [
    "Signature",
    "Accuracy",
    "AUC",
    "95% CI",
    "Sensitivity",
    "Specificity",
    "PPV",
    "NPV",
    "Precision",
    "Recall",
    "F1",
    "Threshold",
    "Cohort",
]
_NUMERIC_COLUMNS = [
    "Accuracy",
    "AUC",
    "Sensitivity",
    "Specificity",
    "PPV",
    "NPV",
    "Precision",
    "Recall",
    "F1",
    "Threshold",
]


@dataclass
class SignatureRun:
    """一个签名的算法、筛选结果和模型预测。"""

    name: str
    model_name: str
    selection: SelectionResult
    result: ModelingResult


@dataclass(frozen=True)
class ComparisonArtifacts:
    """一次签名比较的全部输出位置。"""

    metrics_csv: Path
    metrics_xlsx: Path
    predictions_csv: Path
    delong_csv: Path
    matrix_csvs: tuple[Path, ...]
    figure_paths: tuple[Path, ...]
    curve_paths: tuple[Path, ...]
    idi_nri_csv: Path
    model_paths: tuple[Path, ...]


def _slugify(name: str) -> str:
    """把英文签名名称转换为稳定的模型目录名。"""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    if not slug:
        raise ConfigError([f"无法从签名名称 {name!r} 生成英文目录名"], code="E2002")
    return slug.lower()


def _group_path(cfg: ProjectConfig, split_index: int) -> Path:
    """返回指定轮次的 group_N.csv；比较必须使用明确的训练/验证归属。"""
    output_dir = cfg.resolve(cfg.raw["split"]["output_dir"])
    path = output_dir / f"group_{split_index}.csv"
    if not path.is_file():
        raise SelectionError(
            "E5001",
            f"找不到 {path}；请先执行 split 生成 group_{split_index}.csv，再运行 compare",
        )
    return path


def _run_signature(
    cfg: ProjectConfig,
    signature: dict,
    clinical_path: Path,
    seed: int,
    output_dir: Path,
) -> SignatureRun:
    """在同一 group 上独立完成一个签名的筛选与指定算法训练。"""
    name = str(signature["name"])
    model_name = signature.get("model")
    if model_name is None:
        raise ConfigError(
            [f"comparison.signatures 中 {name!r} 的 model 仍为 null；请先填写确认的算法"],
            code="E2002",
        )
    feature_path = cfg.resolve(str(signature["feature_csv"]))
    if not feature_path.is_file():
        raise SelectionError(
            "E5001",
            f"签名 {name} 的特征表不存在: {feature_path}；请检查 comparison.signatures.feature_csv",
        )

    dataset = load_modeling_dataset(
        cfg,
        clinical_path=clinical_path,
        feature_path=feature_path,
    )
    selection = run_selection(cfg, dataset, seed=seed)
    signature_raw = copy.deepcopy(cfg.raw)
    signature_raw["modeling"]["models"] = [model_name]
    signature_cfg = ProjectConfig(raw=signature_raw, config_path=cfg.config_path)
    result = train_and_evaluate(
        signature_cfg,
        dataset,
        selection,
        seed=seed,
        models_dir=output_dir,
        model_filename_prefix=_slugify(name),
    )
    print(
        f"[OK]   {name}: model={model_name}, "
        f"selected_features={len(selection.selected_features)}, "
        f"train={len(dataset.train)}, valid={len(dataset.valid)}"
    )
    return SignatureRun(name, str(model_name), selection, result)


def _metric_table(runs: list[SignatureRun]) -> pd.DataFrame:
    """按 Train 块、Valid 块生成与论文汇总表一致的指标布局。"""
    rows: list[dict] = []
    for cohort, dataset_name in (("train", "Train"), ("valid", "Valid")):
        for run in runs:
            selected = run.result.metrics.loc[
                (run.result.metrics["model"] == run.model_name)
                & (run.result.metrics["dataset"] == cohort)
            ]
            if len(selected) != 1:
                raise ModelingError(
                    "E6002",
                    f"签名 {run.name}/{cohort} 应有且仅有一条指标，实际为 {len(selected)} 条",
                )
            values = selected.iloc[0]
            rows.append({
                "Signature": run.name,
                "Accuracy": float(values["accuracy"]),
                "AUC": float(values["auc"]),
                "95% CI": (
                    f"{float(values['auc_ci_lower']):.3f} - "
                    f"{float(values['auc_ci_upper']):.3f}"
                ),
                "Sensitivity": float(values["sensitivity"]),
                "Specificity": float(values["specificity"]),
                "PPV": float(values["ppv"]),
                "NPV": float(values["npv"]),
                "Precision": float(values["precision"]),
                "Recall": float(values["recall"]),
                "F1": float(values["f1"]),
                "Threshold": float(values["threshold"]),
                "Cohort": dataset_name,
            })
    table = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    table[_NUMERIC_COLUMNS] = table[_NUMERIC_COLUMNS].round(3)
    return table


def _prediction_table(runs: list[SignatureRun]) -> pd.DataFrame:
    """按 ID 一对一合并各签名预测，并核对标签、队列和病例集合。"""
    wide: pd.DataFrame | None = None
    for run in runs:
        predictions = run.result.predictions.loc[
            run.result.predictions["model"] == run.model_name,
            ["ID", "label", "split", "probability", "predicted_label", "threshold"],
        ].copy()
        if predictions["ID"].duplicated().any():
            duplicated = predictions.loc[predictions["ID"].duplicated(), "ID"].iloc[0]
            raise ModelingError("E6002", f"签名 {run.name} 的病例 {duplicated} 预测重复")
        predictions = predictions.rename(columns={
            "probability": f"{run.name}_probability",
            "predicted_label": f"{run.name}_predicted_label",
            "threshold": f"{run.name}_threshold",
        })
        if wide is None:
            wide = predictions
            continue
        before = len(wide)
        wide = wide.merge(
            predictions,
            on="ID",
            how="inner",
            suffixes=("", "_incoming"),
            validate="one_to_one",
            sort=False,
        )
        if len(wide) != before:
            raise ModelingError(
                "E6002",
                f"签名 {run.name} 与首个签名的病例集合不一致；"
                f"交集 {len(wide)} 例，首个签名 {before} 例",
            )
        for column in ("label", "split"):
            incoming = f"{column}_incoming"
            if not wide[column].equals(wide[incoming]):
                raise ModelingError(
                    "E6002", f"签名 {run.name} 与首个签名的 {column} 归属不一致"
                )
            wide = wide.drop(columns=[incoming])
    if wide is None:
        raise ModelingError("E6002", "没有可合并的签名预测")
    cohort_order = pd.Categorical(wide["split"], categories=["train", "valid"], ordered=True)
    wide = wide.assign(_cohort_order=cohort_order).sort_values(
        ["_cohort_order", "ID"], kind="stable"
    ).drop(columns=["_cohort_order"]).reset_index(drop=True)
    return wide


def _delong_table(
    runs: list[SignatureRun],
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """在每个 cohort 内对全部签名两两做相关 AUC 的 DeLong 检验。"""
    rows: list[dict] = []
    matrices: dict[str, pd.DataFrame] = {}
    names = [run.name for run in runs]
    for cohort in ("train", "valid"):
        subset = predictions.loc[predictions["split"] == cohort]
        y_true = subset["label"].to_numpy(dtype=int)
        p_values: dict[tuple[int, int], float] = {}
        for left in range(len(names)):
            for right in range(left + 1, len(names)):
                name_a, name_b = names[left], names[right]
                score_a = subset[f"{name_a}_probability"].to_numpy(dtype=float)
                score_b = subset[f"{name_b}_probability"].to_numpy(dtype=float)
                auc_a, auc_b, difference, z_value, p_value = delong_paired_test(
                    y_true, score_a, score_b
                )
                p_values[(left, right)] = p_value
                rows.append({
                    "cohort": cohort,
                    "signature_1": name_a,
                    "signature_2": name_b,
                    "auc_1": auc_a,
                    "auc_2": auc_b,
                    "auc_difference": difference,
                    "z_statistic": z_value,
                    "p_value": p_value,
                })

        raw = np.full((len(names), len(names)), np.nan, dtype=float)
        for (left, right), p_value in p_values.items():
            raw[right, left] = p_value
        # 与论文热图一致：去掉第一行和最后一列，仅显示下三角。
        matrix = pd.DataFrame(
            raw[1:, :-1], index=names[1:], columns=names[:-1]
        )
        matrices[cohort] = matrix
    return pd.DataFrame(rows), matrices


def _configure_font() -> None:
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except Exception as exc:  # noqa: BLE001 - 统一给出可操作的字体错误
        raise ModelingError(
            "E6004",
            "未找到 Times New Roman 字体，无法生成比较图；"
            "请安装该字体并重启终端后重试",
        ) from exc
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "axes.unicode_minus": False,
    })


def _save_delong_heatmap(
    matrix: pd.DataFrame,
    cohort: str,
    path: Path,
    dpi: int,
) -> None:
    """把下三角 P 值矩阵保存为全英文 Times New Roman PNG。"""
    _configure_font()
    width = max(5.2, 1.8 * matrix.shape[1] + 2.4)
    height = max(4.2, 1.35 * matrix.shape[0] + 2.2)
    fig, ax = plt.subplots(figsize=(width, height))
    cmap = plt.get_cmap("Blues_r").copy()
    cmap.set_bad("#f2f2f2")
    image = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(matrix.shape[1]), labels=matrix.columns)
    ax.set_yticks(np.arange(matrix.shape[0]), labels=matrix.index)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Signature")
    ax.set_ylabel("Signature")
    ax.set_title(f"{'Train' if cohort == 'train' else 'Valid'} DeLong P Values")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iloc[row, column]
            if pd.isna(value):
                continue
            text = "<0.0001" if value < 0.0001 else f"{value:.4f}"
            color = "white" if value < 0.5 else "black"
            ax.text(column, row, text, ha="center", va="center", color=color, fontsize=10)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("P value")
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=dpi, format="png", bbox_inches="tight")
    finally:
        plt.close(fig)



def _signature_colors(names: list[str]) -> dict[str, str]:
    palette = (
        "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
        "#ff7f0e", "#17becf", "#e377c2", "#8c564b",
    )
    return {name: palette[index % len(palette)] for index, name in enumerate(names)}


def _cohort_title(cohort: str) -> str:
    return "Training Set" if cohort == "train" else "Validation Set"


def _plot_roc_comparison(
    path: Path,
    cohort: str,
    predictions: pd.DataFrame,
    runs: list[SignatureRun],
    dpi: int,
) -> None:
    _configure_font()
    subset = predictions.loc[predictions["split"] == cohort]
    y_true = subset["label"].to_numpy(dtype=int)
    colors = _signature_colors([run.name for run in runs])
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    for run in runs:
        probability = subset[f"{run.name}_probability"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y_true, probability)
        metric = run.result.metrics.loc[
            (run.result.metrics["model"] == run.model_name)
            & (run.result.metrics["dataset"] == cohort)
        ]
        auc_value = float(metric.iloc[0]["auc"])
        ax.plot(
            fpr,
            tpr,
            color=colors[run.name],
            lw=2.2,
            label=f"{run.name} | {run.model_name} | AUC = {auc_value:.3f}",
        )
    ax.plot([0, 1], [0, 1], color="#777777", lw=1.1, ls="--", label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Comparison - {_cohort_title(cohort)}")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(alpha=0.18)
    _save_figure(fig, path, dpi)


def _plot_calibration_comparison(
    path: Path,
    cohort: str,
    predictions: pd.DataFrame,
    runs: list[SignatureRun],
    bins: int,
    dpi: int,
) -> None:
    _configure_font()
    subset = predictions.loc[predictions["split"] == cohort]
    y_true = subset["label"].to_numpy(dtype=int)
    colors = _signature_colors([run.name for run in runs])
    fig, ax = plt.subplots(figsize=(6.2, 5.3))
    ax.plot([0, 1], [0, 1], color="#777777", ls="--", lw=1.1, label="Ideal")
    for run in runs:
        probability = subset[f"{run.name}_probability"].to_numpy(dtype=float)
        try:
            observed, predicted = calibration_curve(
                y_true,
                probability,
                n_bins=bins,
                strategy="uniform",
            )
        except Exception as exc:  # noqa: BLE001 - 转为明确的签名/队列错误
            raise ModelingError(
                "E6003",
                f"签名 {run.name}/{cohort} 校准曲线无法计算: {exc}",
            ) from exc
        ax.plot(
            predicted,
            observed,
            color=colors[run.name],
            marker="o",
            lw=2.0,
            label=f"{run.name} | {run.model_name}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title(f"Calibration Comparison - {_cohort_title(cohort)}")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.grid(alpha=0.18)
    _save_figure(fig, path, dpi)


def _plot_dca_comparison(
    path: Path,
    cohort: str,
    predictions: pd.DataFrame,
    runs: list[SignatureRun],
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
    dpi: int,
) -> None:
    _configure_font()
    subset = predictions.loc[predictions["split"] == cohort]
    y_true = subset["label"].to_numpy(dtype=int)
    intervals = max(1, int(round((threshold_max - threshold_min) / threshold_step)))
    thresholds = np.linspace(threshold_min, threshold_max, intervals + 1)
    colors = _signature_colors([run.name for run in runs])
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    benefits = []
    for run in runs:
        probability = subset[f"{run.name}_probability"].to_numpy(dtype=float)
        model_benefit = _dca_net_benefit(y_true, probability, thresholds)
        benefits.append(model_benefit)
        ax.plot(
            thresholds,
            model_benefit,
            color=colors[run.name],
            lw=2.2,
            label=f"{run.name} | {run.model_name}",
        )
    prevalence = float(np.mean(y_true == 1))
    all_benefit = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
    ax.plot(thresholds, all_benefit, color="#555555", lw=1.4, ls="--", label="Treat all")
    ax.axhline(0, color="#777777", lw=1.1, ls=":", label="Treat none")
    upper_values = np.concatenate([*benefits, all_benefit, np.asarray([0.0])])
    finite_upper = upper_values[np.isfinite(upper_values)]
    upper = max(0.05, float(np.max(finite_upper)) * 1.15) if finite_upper.size else 0.05
    ax.set_xlim(threshold_min, threshold_max)
    ax.set_ylim(-0.05, upper)
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title(f"DCA Comparison - {_cohort_title(cohort)}")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.grid(alpha=0.18)
    _save_figure(fig, path, dpi)


def _normal_inference(effect: float, standard_error: float) -> tuple[float, float, float, float]:
    """返回 z、双侧 P 值和正态近似 95% CI。"""
    if not np.isfinite(standard_error):
        return float("nan"), float("nan"), float("nan"), float("nan")
    if standard_error <= 0:
        if abs(effect) <= 1e-12:
            return 0.0, 1.0, 0.0, 0.0
        z_value = float(np.copysign(np.inf, effect))
        return z_value, 0.0, float("nan"), float("nan")
    z_value = effect / standard_error
    p_value = float(2 * norm.sf(abs(z_value)))
    half_width = float(norm.ppf(0.975) * standard_error)
    return z_value, p_value, effect - half_width, effect + half_width


def _idi_nri_table(
    predictions: pd.DataFrame,
    runs: list[SignatureRun],
) -> pd.DataFrame:
    """按 signature_1 为新模型、signature_2 为旧模型计算 IDI 与分类 NRI。"""
    rows: list[dict] = []
    names = [run.name for run in runs]
    for cohort in ("train", "valid"):
        subset = predictions.loc[predictions["split"] == cohort]
        y_true = subset["label"].to_numpy(dtype=int)
        event_mask = y_true == 1
        nonevent_mask = ~event_mask
        n_events = int(event_mask.sum())
        n_nonevents = int(nonevent_mask.sum())
        if n_events == 0 or n_nonevents == 0:
            raise ModelingError("E6002", f"{cohort} 必须同时包含阳性和阴性病例才能计算 IDI/NRI")
        for left in range(len(names)):
            for right in range(left + 1, len(names)):
                new_name, old_name = names[left], names[right]
                new_probability = subset[f"{new_name}_probability"].to_numpy(dtype=float)
                old_probability = subset[f"{old_name}_probability"].to_numpy(dtype=float)
                difference = new_probability - old_probability
                event_difference = float(np.mean(difference[event_mask]))
                nonevent_difference = float(np.mean(difference[nonevent_mask]))
                idi = event_difference - nonevent_difference
                if n_events >= 2 and n_nonevents >= 2:
                    idi_variance = (
                        float(np.var(difference[event_mask], ddof=1) / n_events)
                        + float(np.var(difference[nonevent_mask], ddof=1) / n_nonevents)
                    )
                    idi_se = float(np.sqrt(max(0.0, idi_variance)))
                else:
                    idi_se = float("nan")
                idi_z, idi_p, idi_low, idi_high = _normal_inference(idi, idi_se)

                new_class = subset[f"{new_name}_predicted_label"].to_numpy(dtype=int)
                old_class = subset[f"{old_name}_predicted_label"].to_numpy(dtype=int)
                event_up = int(np.sum(event_mask & (old_class == 0) & (new_class == 1)))
                event_down = int(np.sum(event_mask & (old_class == 1) & (new_class == 0)))
                nonevent_up = int(np.sum(nonevent_mask & (old_class == 0) & (new_class == 1)))
                nonevent_down = int(np.sum(nonevent_mask & (old_class == 1) & (new_class == 0)))

                event_nri = (event_up - event_down) / n_events
                nonevent_nri = (nonevent_down - nonevent_up) / n_nonevents
                event_p_up = event_up / n_events
                event_p_down = event_down / n_events
                nonevent_p_up = nonevent_up / n_nonevents
                nonevent_p_down = nonevent_down / n_nonevents
                event_variance = (
                    event_p_up + event_p_down - (event_p_up - event_p_down) ** 2
                ) / n_events
                nonevent_variance = (
                    nonevent_p_up + nonevent_p_down
                    - (nonevent_p_up - nonevent_p_down) ** 2
                ) / n_nonevents
                nri_se = float(np.sqrt(max(0.0, event_variance + nonevent_variance)))
                nri = event_nri + nonevent_nri
                nri_z, nri_p, nri_low, nri_high = _normal_inference(nri, nri_se)

                rows.append({
                    "cohort": cohort,
                    "signature_1": new_name,
                    "signature_2": old_name,
                    "idi": idi,
                    "idi_se": idi_se,
                    "idi_ci_lower": idi_low,
                    "idi_ci_upper": idi_high,
                    "idi_z": idi_z,
                    "idi_p_value": idi_p,
                    "nri_event": event_nri,
                    "nri_nonevent": nonevent_nri,
                    "nri": nri,
                    "nri_se": nri_se,
                    "nri_ci_lower": nri_low,
                    "nri_ci_upper": nri_high,
                    "nri_z": nri_z,
                    "nri_p_value": nri_p,
                    "event_up": event_up,
                    "event_down": event_down,
                    "nonevent_up": nonevent_up,
                    "nonevent_down": nonevent_down,
                })
    return pd.DataFrame(rows)


def _write_excel(
    table: pd.DataFrame,
    path: Path,
    idi_nri: pd.DataFrame | None = None,
) -> None:
    """写出指标与可选 IDI/NRI 工作表，并固定可读列宽和数字格式。"""
    sheets = [("Model Comparison", table)]
    if idi_nri is not None:
        sheets.append(("IDI_NRI", idi_nri))
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, frame in sheets:
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            worksheet = writer.sheets[sheet_name]
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for cell in worksheet[1]:
                font = copy_style(cell.font)
                font.bold = True
                cell.font = font
            for column_index, column in enumerate(frame.columns, start=1):
                values = frame[column].astype(str).tolist()
                width = min(32, max(len(str(column)) + 2, *(len(value) + 2 for value in values)))
                worksheet.column_dimensions[
                    worksheet.cell(1, column_index).column_letter
                ].width = width
            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        header = str(frame.columns[cell.column - 1]).lower()
                        cell.number_format = "0.000000" if "p_value" in header else "0.000"


def run_comparison(cfg: ProjectConfig, split_index: int | None = None) -> ComparisonArtifacts:
    """执行配置中的全部签名比较；不自动选择算法，也不串联 SHAP。"""
    settings = cfg.raw.get("comparison")
    if not isinstance(settings, dict):
        raise ConfigError(
            ["缺少 comparison 配置段；请按 config.example.yaml 填写至少两个签名及各自算法"],
            code="E2002",
        )
    if split_index is None:
        split_index = int(settings["split"])
    if split_index < 1:
        raise ConfigError(["--split 必须是 >=1 的整数"], code="E2002")

    signatures = list(settings["signatures"])
    missing_models = [
        str(signature.get("name", index))
        for index, signature in enumerate(signatures)
        if signature.get("model") is None
    ]
    if missing_models:
        raise ConfigError(
            [f"请先为以下签名填写确认的 model: {', '.join(missing_models)}"],
            code="E2002",
        )
    for signature in signatures:
        feature_path = cfg.resolve(str(signature["feature_csv"]))
        if not feature_path.is_file():
            raise SelectionError(
                "E5001",
                f"签名 {signature['name']} 的特征表不存在: {feature_path}；"
                "请检查 comparison.signatures.feature_csv",
            )
    clinical_path = _group_path(cfg, split_index)
    seed = int(cfg.raw.get("project", {}).get("random_seed", 42)) + split_index - 1
    output_dir = prepare_output_dir(cfg, "comparison", f"split_{split_index}")
    runs = [
        _run_signature(
            cfg,
            signature,
            clinical_path,
            seed,
            output_dir,
        )
        for signature in signatures
    ]

    metrics = _metric_table(runs)
    predictions = _prediction_table(runs)
    delong, matrices = _delong_table(runs, predictions)
    idi_nri = _idi_nri_table(predictions, runs)

    metrics_csv = output_dir / "model_comparison.csv"
    metrics_xlsx = output_dir / "model_comparison.xlsx"
    predictions_csv = output_dir / "case_predictions.csv"
    delong_csv = output_dir / "delong_pairwise.csv"
    idi_nri_csv = output_dir / "idi_nri_pairwise.csv"

    metrics.to_csv(metrics_csv, index=False, encoding="utf-8-sig", lineterminator="\n")
    _write_excel(metrics, metrics_xlsx, idi_nri)
    predictions.to_csv(predictions_csv, index=False, encoding="utf-8-sig", lineterminator="\n")
    delong.to_csv(delong_csv, index=False, encoding="utf-8-sig", lineterminator="\n")
    idi_nri.to_csv(idi_nri_csv, index=False, encoding="utf-8-sig", lineterminator="\n")

    matrix_csvs: list[Path] = []
    figure_paths: list[Path] = []
    dpi = int(cfg.raw["report"]["figure_dpi"])
    for cohort, matrix in matrices.items():
        matrix_path = output_dir / f"delong_{cohort}_matrix.csv"
        matrix.to_csv(matrix_path, encoding="utf-8-sig", lineterminator="\n")
        matrix_csvs.append(matrix_path)
        figure_path = output_dir / f"delong_{cohort}.png"
        _save_delong_heatmap(matrix, cohort, figure_path, dpi)
        figure_paths.append(figure_path)

    report_settings = cfg.raw["report"]
    calibration_bins = int(report_settings["calibration_bins"])
    threshold_min = float(report_settings["dca_threshold_min"])
    threshold_max = float(report_settings["dca_threshold_max"])
    threshold_step = float(report_settings["dca_threshold_step"])
    curve_paths: list[Path] = []
    for cohort in ("train", "valid"):
        roc_path = output_dir / f"roc_comparison_{cohort}.png"
        _plot_roc_comparison(roc_path, cohort, predictions, runs, dpi)
        curve_paths.append(roc_path)

        calibration_path = output_dir / f"calibration_comparison_{cohort}.png"
        _plot_calibration_comparison(
            calibration_path,
            cohort,
            predictions,
            runs,
            calibration_bins,
            dpi,
        )
        curve_paths.append(calibration_path)

        dca_path = output_dir / f"dca_comparison_{cohort}.png"
        _plot_dca_comparison(
            dca_path,
            cohort,
            predictions,
            runs,
            threshold_min,
            threshold_max,
            threshold_step,
            dpi,
        )
        curve_paths.append(dca_path)

    model_paths = tuple(path for run in runs for path in run.result.model_paths)
    return ComparisonArtifacts(
        metrics_csv=metrics_csv,
        metrics_xlsx=metrics_xlsx,
        predictions_csv=predictions_csv,
        delong_csv=delong_csv,
        matrix_csvs=tuple(matrix_csvs),
        figure_paths=tuple(figure_paths),
        curve_paths=tuple(curve_paths),
        idi_nri_csv=idi_nri_csv,
        model_paths=model_paths,
    )
