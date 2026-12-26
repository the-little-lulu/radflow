# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""配置加载与 schema 校验模块。

职责：读取 YAML 配置、解析相对路径、在加载阶段一次性收集全部配置问题。
设计原则：
    - 所有用户可调参数只允许出现在 YAML 中，代码内禁止硬编码业务路径；
    - 校验不"遇错即停"，把缺字段、非法值、越界路径收集齐后统一抛 ConfigError，
      由 CLI 以退出码 2 呈现（spec 第 2 条）；
    - 输入路径允许位于工作目录之外；除 DICOM 转换、MR 派生预处理目录和
      split.output_dir 的 group_N.csv 和 roi_expansion.output_dir 的派生 mask 外，
      其余写出路径必须落在 work_dir 内。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml

from radflow.core.errors import ConfigError

# spec 第 1 条：v0.1 仅支持 NIfTI 两种后缀
_ALLOWED_SUFFIXES = (".nii", ".nii.gz")
_ALLOWED_MODELS = (
    "LR", "SVM", "KNN", "RandomForest", "ExtraTrees",
    "XGBoost", "LightGBM", "MLP",
)
_ALLOWED_FIGURES = (
    "roc", "roc_summary", "confusion_matrix", "calibration", "dca", "baseline_table",
)


@dataclass
class ProjectConfig:
    """项目配置容器，字段与 config.example.yaml 一一对应。"""

    raw: dict[str, Any]
    config_path: Path

    @property
    def project_dir(self) -> Path:
        """配置文件所在目录，相对路径的解析基准。"""
        return self.config_path.parent

    @property
    def work_dir(self) -> Path:
        """工作目录（一切写出产物的根），解析为绝对路径。"""
        return self.resolve(self.raw["project"]["work_dir"])

    def resolve(self, rel_or_abs: str) -> Path:
        """把配置中的路径解析为绝对路径。"""
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_dir / p).resolve()

    def ensure_within_work_dir(self, target: Path) -> Path:
        """断言写出路径位于 work_dir 之内，越界按配置错误处理（spec 第 22 条）。

        可运行示例
        --------
        >>> from pathlib import Path
        >>> cfg = ProjectConfig({"project": {"work_dir": "/tmp/out"}}, Path("/tmp/c.yaml"))
        >>> cfg.ensure_within_work_dir(Path("/tmp/out/features/a.csv")).name
        'a.csv'
        """
        target = Path(target).resolve()
        if not target.is_relative_to(self.work_dir):
            raise ConfigError(
                [f"写出路径 {target} 越出工作目录 {self.work_dir}，请修改配置"],
                code="E2004",
            )
        return target


def _is_number(value: Any) -> bool:
    """判断是否为数值（bool 是 int 子类，显式排除）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_section(
    problems: list[str],
    data: dict[str, Any],
    section: str,
    required: tuple[str, ...],
) -> dict[str, Any]:
    """取出配置段，缺段或缺必填字段统一登记。"""
    block = data.get(section)
    if not isinstance(block, dict):
        problems.append(f"缺少配置段 [{section}] 或其结构不是键值对")
        return {}
    for key in required:
        if key not in block:
            problems.append(f"[{section}] 缺少必填项 {key}")
    return block


_MODEL_BLOCK_NAMES = {
    "LR": "lr",
    "SVM": "svm",
    "KNN": "knn",
    "RandomForest": "random_forest",
    "ExtraTrees": "extra_trees",
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
    "MLP": "mlp",
}

_MODEL_PARAM_RULES = {
    "lr": {
        "penalty": ("choice", {"l2"}),
        "C": ("positive_number",),
    },
    "svm": {
        "kernel": ("choice", {"linear"}),
        "probability": ("fixed", True),
        "C": ("positive_number",),
    },
    "knn": {
        "n_neighbors": ("positive_int",),
        "weights": ("choice", {"uniform", "distance"}),
        "metric": ("choice", {"minkowski"}),
        "p": ("positive_int",),
        "n_jobs": ("positive_int",),
    },
    "random_forest": {
        "n_estimators": ("positive_int",),
        "max_depth": ("nullable_positive_int",),
        "min_samples_split": ("minimum_int", 2),
        "min_samples_leaf": ("minimum_int", 1),
        "max_features": ("choice", {"sqrt", "log2", None}),
        "bootstrap": ("bool",),
        "n_jobs": ("positive_int",),
    },
    "extra_trees": {
        "n_estimators": ("positive_int",),
        "max_depth": ("nullable_positive_int",),
        "min_samples_split": ("minimum_int", 2),
        "min_samples_leaf": ("minimum_int", 1),
        "max_features": ("choice", {"sqrt", "log2", None}),
        "bootstrap": ("bool",),
        "n_jobs": ("positive_int",),
    },
    "xgboost": {
        "n_estimators": ("positive_int",),
        "max_depth": ("minimum_int", 1),
        "learning_rate": ("positive_number",),
        "subsample": ("unit_interval",),
        "colsample_bytree": ("unit_interval",),
        "min_child_weight": ("nonnegative_number",),
        "gamma": ("nonnegative_number",),
        "reg_alpha": ("nonnegative_number",),
        "reg_lambda": ("nonnegative_number",),
        "objective": ("fixed", "binary:logistic"),
        "eval_metric": ("fixed", "logloss"),
        "tree_method": ("choice", {"hist", "approx", "exact"}),
        "n_jobs": ("positive_int",),
    },
    "lightgbm": {
        "n_estimators": ("positive_int",),
        "learning_rate": ("positive_number",),
        "num_leaves": ("minimum_int", 2),
        "max_depth": ("lightgbm_depth",),
        "subsample": ("unit_interval",),
        "subsample_freq": ("nonnegative_int",),
        "colsample_bytree": ("unit_interval",),
        "min_child_samples": ("minimum_int", 1),
        "reg_alpha": ("nonnegative_number",),
        "reg_lambda": ("nonnegative_number",),
        "objective": ("fixed", "binary"),
        "verbosity": ("fixed", -1),
        "n_jobs": ("positive_int",),
    },
    "mlp": {
        "hidden_layer_sizes": ("hidden_layer_sizes",),
        "activation": ("choice", {"identity", "logistic", "tanh", "relu"}),
        "solver": ("choice", {"lbfgs", "sgd", "adam"}),
        "alpha": ("nonnegative_number",),
        "learning_rate_init": ("positive_number",),
        "max_iter": ("positive_int",),
        "early_stopping": ("bool",),
    },
}


def _validate_model_value(problems, block_name, key, value, rule, location=None):
    """校验单个模型参数或网格候选值，避免把明显非法值留到训练阶段。"""
    kind = rule[0]
    section = location or f"modeling.{block_name}"
    is_int = isinstance(value, int) and not isinstance(value, bool)
    valid = False
    requirement = ""

    if kind == "positive_number":
        valid = _is_number(value) and value > 0
        requirement = "必须是 >0 的数值"
    elif kind == "nonnegative_number":
        valid = _is_number(value) and value >= 0
        requirement = "必须是 >=0 的数值"
    elif kind == "unit_interval":
        valid = _is_number(value) and 0.0 < value <= 1.0
        requirement = "必须落在 (0, 1] 内"
    elif kind == "positive_int":
        valid = is_int and value >= 1
        requirement = "必须是 >=1 的整数"
    elif kind == "nonnegative_int":
        valid = is_int and value >= 0
        requirement = "必须是 >=0 的整数"
    elif kind == "minimum_int":
        minimum = rule[1]
        valid = is_int and value >= minimum
        requirement = f"必须是 >= {minimum} 的整数"
    elif kind == "nullable_positive_int":
        valid = value is None or (is_int and value >= 1)
        requirement = "必须是 null 或 >=1 的整数"
    elif kind == "lightgbm_depth":
        valid = value == -1 or (is_int and value >= 1)
        requirement = "必须是 -1 或 >=1 的整数"
    elif kind == "bool":
        valid = isinstance(value, bool)
        requirement = "必须是 true/false 布尔值"
    elif kind == "fixed":
        expected = rule[1]
        valid = value == expected and isinstance(value, type(expected))
        requirement = f"仅允许 {expected!r}"
    elif kind == "choice":
        allowed = rule[1]
        valid = any(value == candidate for candidate in allowed)
        requirement = f"仅允许 {sorted(allowed, key=lambda item: str(item))}"
    elif kind == "hidden_layer_sizes":
        valid = (
            isinstance(value, (list, tuple))
            and bool(value)
            and all(
                isinstance(size, int)
                and not isinstance(size, bool)
                and size >= 1
                for size in value
            )
        )
        requirement = "必须是非空的正整数列表"

    if not valid:
        problems.append(
            f"[{section}] {key}={value!r} {requirement}（E2002）"
        )


def _validate_model_block(problems, modeling, model_name):
    block_name = _MODEL_BLOCK_NAMES[model_name]
    rules = _MODEL_PARAM_RULES[block_name]
    block = modeling.get(block_name)
    if not isinstance(block, dict):
        problems.append(f"[modeling.{block_name}] 缺少配置段或其结构不是键值对")
        return
    for key, rule in rules.items():
        if key not in block:
            problems.append(f"[modeling.{block_name}] 缺少必填项 {key}")
        else:
            _validate_model_value(problems, block_name, key, block[key], rule)


def validate_config(data: dict[str, Any]) -> list[str]:
    """对加载后的原始配置做全量 schema 校验，返回全部问题文案（空列表即通过）。"""
    problems: list[str] = []

    project = _check_section(problems, data, "project", ("work_dir",))
    data_cfg = _check_section(
        problems, data, "data",
        ("image_dir", "mask_dir", "image_suffix", "mask_suffix", "id_column", "label_column"),
    )
    expansion = None
    if "roi_expansion" in data:
        expansion = _check_section(
            problems,
            data,
            "roi_expansion",
            ("source_label", "ring_label", "radius_pixels", "output_dir"),
        )

    extraction = _check_section(
        problems, data, "extraction", ("pyradiomics_yaml", "n_jobs"),
    )
    split = _check_section(
        problems, data, "split",
        ("train_ratio", "stratify_by_label", "cv_enabled", "cv_folds",
         "repeats", "output_dir"),
    )
    selection = _check_section(
        problems, data, "selection",
        ("normalize", "variance_threshold", "corr_method", "corr_threshold",
         "corr_keep", "lasso_cv_folds", "lasso_cv_points", "coef_threshold"),
    )
    modeling = _check_section(
        problems, data, "modeling",
        ("models", "threshold", "ci_method", "grid_search", "smote"),
    )
    report = _check_section(
        problems, data, "report",
        ("language", "markdown_report", "figure_format", "figure_dpi",
         "calibration_bins", "dca_threshold_min", "dca_threshold_max", "figures"),
    )

    # shap 为可选扩展段；缺省时保持旧配置兼容，显式提供时完整校验。
    shap = None
    if "shap" in data:
        shap = _check_section(
            problems, data, "shap",
            ("enabled", "model", "datasets", "max_display", "background_samples",
             "save_values", "waterfall_dataset", "waterfall_sample_id"),
        )

    # comparison 为可选的手动多签名比较段；model=null 表示等待用户逐项指定。
    comparison = None
    if "comparison" in data:
        comparison = _check_section(
            problems, data, "comparison", ("split", "signatures"),
        )

    # project
    if project:
        if not isinstance(project.get("work_dir"), str) or not project["work_dir"].strip():
            problems.append("[project] work_dir 必须是非空字符串路径")
        if "random_seed" in project and not isinstance(project["random_seed"], int):
            problems.append("[project] random_seed 必须是整数")

    # data
    if data_cfg:
        for key in ("image_suffix", "mask_suffix"):
            value = data_cfg.get(key)
            if value is not None and value not in _ALLOWED_SUFFIXES:
                problems.append(
                    f"[data] {key}={value!r} 不受支持，v0.1 仅允许 .nii 或 .nii.gz（E2002）"
                )
        for key in (
            "image_dir", "mask_dir", "preprocess_dir", "id_column", "label_column"
        ):
            value = data_cfg.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                problems.append(f"[data] {key} 必须是非空字符串")
        if "input_is_preprocessed" in data_cfg and not isinstance(
            data_cfg["input_is_preprocessed"], bool
        ):
            problems.append("[data] input_is_preprocessed 必须是 true/false 布尔值")

    # roi_expansion 是独立 expand 命令的可选配置段；不影响既有提取流程。
    if expansion:
        for key in ("source_label", "ring_label", "radius_pixels"):
            value = expansion.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                problems.append(f"[roi_expansion] {key} 必须是 >=1 的整数（E2005）")
        if (
            isinstance(expansion.get("source_label"), int)
            and isinstance(expansion.get("ring_label"), int)
            and expansion["source_label"] == expansion["ring_label"]
        ):
            problems.append("[roi_expansion] source_label 与 ring_label 必须不同（E2002）")
        output_dir = expansion.get("output_dir")
        if not isinstance(output_dir, str) or not output_dir.strip():
            problems.append("[roi_expansion] output_dir 必须是非空字符串路径")

    # extraction
    if extraction:
        n_jobs = extraction.get("n_jobs")
        if not isinstance(n_jobs, int) or n_jobs < 1:
            problems.append("[extraction] n_jobs 必须是 >=1 的整数")
        if not isinstance(extraction.get("pyradiomics_yaml"), str):
            problems.append("[extraction] pyradiomics_yaml 必须是字符串路径")

    # split
    if split:
        ratio = split.get("train_ratio")
        if not _is_number(ratio) or not 0.0 < ratio < 1.0:
            problems.append("[split] train_ratio 必须落在开区间 (0, 1) 内（E2005）")
        for key in ("stratify_by_label", "cv_enabled"):
            if not isinstance(split.get(key), bool):
                problems.append(f"[split] {key} 必须是 true/false 布尔值")
        folds = split.get("cv_folds")
        if not isinstance(folds, int) or folds < 2:
            problems.append("[split] cv_folds 必须是 >=2 的整数")
        repeats = split.get("repeats")
        if not isinstance(repeats, int) or repeats < 1:
            problems.append("[split] repeats 必须是 >=1 的整数")
        output_dir = split.get("output_dir")
        if not isinstance(output_dir, str) or not output_dir.strip():
            problems.append("[split] output_dir 必须是非空字符串路径")

    # selection
    if selection:
        steps = selection.get("steps", {})
        if not isinstance(steps, dict):
            problems.append("[selection.steps] 必须是键值对")
        else:
            for step in ("zscore", "variance", "pearson", "mrmr", "lasso"):
                if step in steps and not isinstance(steps[step], bool):
                    problems.append(f"[selection.steps.{step}] 必须是 true/false 布尔值")
        if selection.get("normalize") != "zscore":
            problems.append("[selection] normalize v0.1 仅支持 zscore（E2002）")
        if selection.get("corr_method") != "pearson":
            problems.append("[selection] corr_method v0.1 仅支持 pearson（E2002）")
        if selection.get("corr_keep") != "first":
            problems.append("[selection] corr_keep v0.1 仅支持 first（E2002）")
        if not _is_number(selection.get("variance_threshold")) or selection["variance_threshold"] < 0:
            problems.append("[selection] variance_threshold 必须是 >=0 的数值")
        corr = selection.get("corr_threshold")
        if not _is_number(corr) or not 0.0 < corr <= 1.0:
            problems.append("[selection] corr_threshold 必须落在 (0, 1] 内（E2005）")
        mrmr_n_features = selection.get("mrmr_n_features", 15)
        if (
            not isinstance(mrmr_n_features, int)
            or isinstance(mrmr_n_features, bool)
            or mrmr_n_features < 1
        ):
            problems.append("[selection] mrmr_n_features 必须是 >=1 的整数")
        coef = selection.get("coef_threshold")
        if not _is_number(coef) or not 0.0 <= coef < 1.0:
            problems.append("[selection] coef_threshold 必须落在 [0, 1) 内（E2005）")
        icc_threshold = selection.get("icc_threshold", 0.75)
        if not _is_number(icc_threshold) or not 0.0 <= icc_threshold <= 1.0:
            problems.append("[selection] icc_threshold 必须落在 [0, 1] 内（E2005）")
        if not isinstance(selection.get("lasso_cv_folds"), int) or selection["lasso_cv_folds"] < 2:
            problems.append("[selection] lasso_cv_folds 必须是 >=2 的整数")
        if not isinstance(selection.get("lasso_cv_points"), int) or selection["lasso_cv_points"] < 1:
            problems.append("[selection] lasso_cv_points 必须是 >=1 的整数")

    # modeling
    if modeling:
        models = modeling.get("models")
        if not isinstance(models, list) or not models:
            problems.append("[modeling] models 必须是非空列表")
        elif any(m not in _ALLOWED_MODELS for m in models):
            problems.append(
                f"[modeling] models 只允许 {_ALLOWED_MODELS}，收到 {models}（E2002）"
            )
        requested_models = list(models) if isinstance(models, list) else []
        if isinstance(comparison, dict):
            signatures = comparison.get("signatures")
            if isinstance(signatures, list):
                for signature in signatures:
                    if isinstance(signature, dict):
                        model_name = signature.get("model")
                        if model_name in _ALLOWED_MODELS and model_name not in requested_models:
                            requested_models.append(model_name)
        for model_name in _ALLOWED_MODELS:
            if model_name in ("LR", "SVM") or model_name in requested_models:
                _validate_model_block(problems, modeling, model_name)
        if modeling.get("threshold") != "youden":
            problems.append("[modeling] threshold v0.1 仅支持 youden（E2002）")
        if modeling.get("ci_method") != "delong":
            problems.append("[modeling] ci_method v0.1 仅支持 delong（E2002）")
        grid_search = modeling.get("grid_search")
        if not isinstance(grid_search, bool):
            problems.append("[modeling] grid_search 必须是 true/false 布尔值")
        elif grid_search:
            if "grid_search_cv_folds" not in modeling:
                problems.append("[modeling] grid_search=true 时缺少 grid_search_cv_folds")
            if "grid_search_scoring" not in modeling:
                problems.append("[modeling] grid_search=true 时缺少 grid_search_scoring")
            if "grid_search_n_jobs" not in modeling:
                problems.append("[modeling] grid_search=true 时缺少 grid_search_n_jobs")

        if "grid_search_cv_folds" in modeling:
            folds = modeling["grid_search_cv_folds"]
            if not isinstance(folds, int) or isinstance(folds, bool) or folds < 2:
                problems.append("[modeling] grid_search_cv_folds 必须是 >=2 的整数")
        if "grid_search_scoring" in modeling:
            if modeling["grid_search_scoring"] != "roc_auc":
                problems.append("[modeling] grid_search_scoring 当前仅支持 roc_auc（E2002）")
        if "grid_search_n_jobs" in modeling:
            jobs = modeling["grid_search_n_jobs"]
            if not isinstance(jobs, int) or isinstance(jobs, bool) or jobs < 1:
                problems.append("[modeling] grid_search_n_jobs 必须是 >=1 的整数")

        if grid_search is True:
            param_grids = modeling.get("param_grids")
            if not isinstance(param_grids, dict):
                problems.append("[modeling] grid_search=true 时必须提供 param_grids 键值对")
            else:
                for model_name in _ALLOWED_MODELS:
                    if model_name not in requested_models:
                        continue
                    block_name = _MODEL_BLOCK_NAMES[model_name]
                    rules = _MODEL_PARAM_RULES[block_name]
                    grid = param_grids.get(model_name)
                    location = f"modeling.param_grids.{model_name}"
                    if not isinstance(grid, dict) or not grid:
                        problems.append(f"[{location}] 必须是非空参数网格")
                        continue
                    for key, candidates in grid.items():
                        if key not in rules:
                            problems.append(f"[{location}] 不支持调参字段 {key}（E2002）")
                            continue
                        if not isinstance(candidates, list) or not candidates:
                            problems.append(f"[{location}] {key} 必须是非空候选值列表")
                            continue
                        for candidate in candidates:
                            _validate_model_value(
                                problems, block_name, key, candidate, rules[key], location=location
                            )

        if modeling.get("smote") is True:
            problems.append("[modeling] smote=true 在第一版不支持，请保持 false（E2003）")
        elif not isinstance(modeling.get("smote"), bool):
            problems.append("[modeling] smote 必须是 true/false 布尔值")

    if comparison:
        split_index = comparison.get("split")
        if (
            not isinstance(split_index, int)
            or isinstance(split_index, bool)
            or split_index < 1
        ):
            problems.append("[comparison] split 必须是 >=1 的整数")
        signatures = comparison.get("signatures")
        if not isinstance(signatures, list) or len(signatures) < 2:
            problems.append("[comparison] signatures 必须是至少包含两个签名的列表")
        else:
            seen_names: set[str] = set()
            for index, signature in enumerate(signatures):
                location = f"comparison.signatures[{index}]"
                if not isinstance(signature, dict):
                    problems.append(f"[{location}] 必须是键值对")
                    continue
                name = signature.get("name")
                if (
                    not isinstance(name, str)
                    or not name.strip()
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]*", name)
                ):
                    problems.append(
                        f"[{location}.name] 必须是非空英文名称，仅允许字母、数字、空格、点、下划线和连字符"
                    )
                elif name.casefold() in seen_names:
                    problems.append(f"[{location}.name] 签名名称不得重复: {name}")
                else:
                    seen_names.add(name.casefold())
                feature_csv = signature.get("feature_csv")
                if not isinstance(feature_csv, str) or not feature_csv.strip():
                    problems.append(f"[{location}.feature_csv] 必须是非空字符串路径")
                model_name = signature.get("model")
                if model_name is not None and model_name not in _ALLOWED_MODELS:
                    problems.append(
                        f"[{location}.model] 必须为 null 或 {_ALLOWED_MODELS} 之一（E2002）"
                    )

    # report
    if report:
        if report.get("language") != "zh":
            problems.append("[report] language v0.1 仅支持 zh（E2002）")
        if report.get("markdown_report") is not True:
            problems.append("[report] markdown_report 必须为 true，v0.1 只产出 Markdown 报告")
        if report.get("figure_format") != "png":
            problems.append("[report] figure_format v0.1 仅支持 png（E2002）")
        if not isinstance(report.get("figure_dpi"), int) or report["figure_dpi"] <= 0:
            problems.append("[report] figure_dpi 必须是正整数")
        if not isinstance(report.get("calibration_bins"), int) or report["calibration_bins"] < 2:
            problems.append("[report] calibration_bins 必须是 >=2 的整数")
        dca_min, dca_max = report.get("dca_threshold_min"), report.get("dca_threshold_max")
        if not (_is_number(dca_min) and _is_number(dca_max) and 0.0 < dca_min < dca_max < 1.0):
            problems.append(
                "[report] 需满足 0 < dca_threshold_min < dca_threshold_max < 1（E2005）"
            )
        figures = report.get("figures")
        if not isinstance(figures, list) or not figures:
            problems.append("[report] figures 必须是非空列表")
        elif any(f not in _ALLOWED_FIGURES for f in figures):
            problems.append(f"[report] figures 含未知项 {figures}，仅允许 {_ALLOWED_FIGURES}（E2002）")

        baseline_csv = report.get("baseline_csv")
        if baseline_csv is not None and (
            not isinstance(baseline_csv, str) or not baseline_csv.strip()
        ):
            problems.append("[report] baseline_csv 必须是 null 或非空字符串路径")

        continuous = report.get("baseline_continuous_columns", [])
        if not isinstance(continuous, list) or any(
            not isinstance(column, str) or not column.strip() for column in continuous
        ):
            problems.append("[report] baseline_continuous_columns 必须是字符串列表")
        elif len(set(continuous)) != len(continuous):
            problems.append("[report] baseline_continuous_columns 不得包含重复列名")

        dca_step = report.get("dca_threshold_step", 0.01)
        if not _is_number(dca_step) or dca_step <= 0:
            problems.append("[report] dca_threshold_step 必须是大于 0 的数值（E2005）")

    if shap:
        if not isinstance(shap.get("enabled"), bool):
            problems.append("[shap] enabled 必须是 true/false 布尔值")
        model_name = shap.get("model")
        if model_name is not None and model_name not in _ALLOWED_MODELS:
            problems.append(
                f"[shap] model 必须为 null 或 {_ALLOWED_MODELS} 之一（E2002）"
            )
        if shap.get("enabled") is True and model_name is None:
            problems.append("[shap] enabled=true 时必须明确指定 model；程序不会按 AUC 自动选模")
        if (
            model_name in _ALLOWED_MODELS
            and isinstance(modeling, dict)
            and model_name not in requested_models
        ):
            problems.append(f"[shap] model={model_name} 不在 modeling.models 中")
        datasets = shap.get("datasets")
        if not isinstance(datasets, list) or not datasets:
            problems.append("[shap] datasets 必须是非空列表")
        elif any(name not in ("train", "valid") for name in datasets):
            problems.append("[shap] datasets 仅允许 train、valid")
        elif len(set(datasets)) != len(datasets):
            problems.append("[shap] datasets 不得包含重复数据集")
        max_display = shap.get("max_display")
        if not isinstance(max_display, int) or isinstance(max_display, bool) or max_display < 1:
            problems.append("[shap] max_display 必须是 >=1 的整数")
        background_samples = shap.get("background_samples")
        if (
            not isinstance(background_samples, int)
            or isinstance(background_samples, bool)
            or background_samples < 2
        ):
            problems.append("[shap] background_samples 必须是 >=2 的整数")
        if not isinstance(shap.get("save_values"), bool):
            problems.append("[shap] save_values 必须是 true/false 布尔值")
        waterfall_dataset = shap.get("waterfall_dataset")
        if waterfall_dataset not in ("train", "valid"):
            problems.append("[shap] waterfall_dataset 仅允许 train 或 valid")
        sample_id = shap.get("waterfall_sample_id")
        if sample_id is not None and (
            not isinstance(sample_id, str) or not sample_id.strip()
        ):
            problems.append("[shap] waterfall_sample_id 必须是 null 或非空字符串")
        if (
            sample_id is not None
            and isinstance(datasets, list)
            and waterfall_dataset in ("train", "valid")
            and waterfall_dataset not in datasets
        ):
            problems.append("[shap] waterfall_dataset 必须包含在 datasets 中")

    return problems


def load_config(config_path: str | Path) -> ProjectConfig:
    """加载 YAML、执行全量 schema 校验后返回 ProjectConfig。

    Raises
    ------
    ConfigError
        配置存在任何 schema 问题，problems 字段携带全部问题清单（退出码 2）。
    """
    path = Path(config_path).resolve()
    if not path.exists():
        raise ConfigError([f"配置文件不存在: {path}"], code="E2001")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(["配置文件根节点必须是键值对结构"], code="E2001")

    problems = validate_config(data)
    if problems:
        raise ConfigError(problems, code="E2001")
    return ProjectConfig(raw=data, config_path=path)