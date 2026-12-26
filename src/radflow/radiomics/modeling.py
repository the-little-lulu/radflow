# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""T6.1–T6.4/T6.6–T6.7：八种模型训练、约登阈值、DeLong 指标、预测明细与 skops 包。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from skops import io as skops_io
from xgboost import XGBClassifier

from radflow.core.config import ProjectConfig
from radflow.core.output_layout import prepare_output_dir
from radflow.core.errors import ModelingError
from radflow.radiomics.delong import delong_auc_ci
from radflow.radiomics.select_features import ModelingDataset, SelectionResult


@dataclass
class ModelingResult:
    """全部已配置模型的指标与合并后的病例级预测。"""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    model_paths: tuple[Path, ...]


def youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """在训练集 ROC 上最大化 Sensitivity + Specificity - 1。"""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    youden = tpr - fpr
    best_index = int(np.argmax(youden))
    threshold = float(thresholds[best_index])
    if not np.isfinite(threshold):
        finite = np.flatnonzero(np.isfinite(thresholds))
        if finite.size == 0:
            raise ModelingError("E6002", "无法从训练集 ROC 得到有限的约登阈值")
        best_finite = finite[np.argmax(youden[finite])]
        threshold = float(thresholds[best_finite])
    return threshold


def _metric_row(
    model_name: str,
    dataset_name: str,
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    n_features: int,
) -> dict:
    y_pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    auc, ci_low, ci_high = delong_auc_ci(y_true, probability)
    return {
        "model": model_name,
        "dataset": dataset_name,
        "n_samples": int(len(y_true)),
        "positive_count": int(y_true.sum()),
        "n_features": int(n_features),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": auc,
        "auc_ci_lower": ci_low,
        "auc_ci_upper": ci_high,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(npv),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def _model_instance(name: str, cfg: ProjectConfig, seed: int):
    settings = cfg.raw["modeling"]
    if name == "LR":
        lr = settings["lr"]
        return LogisticRegression(
            penalty=lr["penalty"],
            C=float(lr["C"]),
            solver="lbfgs",
            max_iter=5000,
            random_state=seed,
            class_weight=None,
        )
    if name == "SVM":
        svm = settings["svm"]
        return SVC(
            kernel=svm["kernel"],
            C=float(svm["C"]),
            probability=bool(svm["probability"]),
            random_state=seed,
            class_weight=None,
        )
    if name == "KNN":
        knn = settings["knn"]
        return KNeighborsClassifier(
            n_neighbors=int(knn["n_neighbors"]),
            weights=knn["weights"],
            metric=knn["metric"],
            p=int(knn["p"]),
            n_jobs=int(knn["n_jobs"]),
        )
    if name == "RandomForest":
        forest = settings["random_forest"]
        return RandomForestClassifier(
            n_estimators=int(forest["n_estimators"]),
            max_depth=forest["max_depth"],
            min_samples_split=int(forest["min_samples_split"]),
            min_samples_leaf=int(forest["min_samples_leaf"]),
            max_features=forest["max_features"],
            bootstrap=bool(forest["bootstrap"]),
            random_state=seed,
            n_jobs=int(forest["n_jobs"]),
            class_weight=None,
        )
    if name == "ExtraTrees":
        trees = settings["extra_trees"]
        return ExtraTreesClassifier(
            n_estimators=int(trees["n_estimators"]),
            max_depth=trees["max_depth"],
            min_samples_split=int(trees["min_samples_split"]),
            min_samples_leaf=int(trees["min_samples_leaf"]),
            max_features=trees["max_features"],
            bootstrap=bool(trees["bootstrap"]),
            random_state=seed,
            n_jobs=int(trees["n_jobs"]),
            class_weight=None,
        )
    if name == "XGBoost":
        xgb = settings["xgboost"]
        return XGBClassifier(
            n_estimators=int(xgb["n_estimators"]),
            max_depth=int(xgb["max_depth"]),
            learning_rate=float(xgb["learning_rate"]),
            subsample=float(xgb["subsample"]),
            colsample_bytree=float(xgb["colsample_bytree"]),
            min_child_weight=float(xgb["min_child_weight"]),
            gamma=float(xgb["gamma"]),
            reg_alpha=float(xgb["reg_alpha"]),
            reg_lambda=float(xgb["reg_lambda"]),
            objective=xgb["objective"],
            eval_metric=xgb["eval_metric"],
            tree_method=xgb["tree_method"],
            random_state=seed,
            n_jobs=int(xgb["n_jobs"]),
        )
    if name == "LightGBM":
        lgbm = settings["lightgbm"]
        return LGBMClassifier(
            n_estimators=int(lgbm["n_estimators"]),
            learning_rate=float(lgbm["learning_rate"]),
            num_leaves=int(lgbm["num_leaves"]),
            max_depth=int(lgbm["max_depth"]),
            subsample=float(lgbm["subsample"]),
            subsample_freq=int(lgbm["subsample_freq"]),
            colsample_bytree=float(lgbm["colsample_bytree"]),
            min_child_samples=int(lgbm["min_child_samples"]),
            reg_alpha=float(lgbm["reg_alpha"]),
            reg_lambda=float(lgbm["reg_lambda"]),
            objective=lgbm["objective"],
            verbosity=int(lgbm["verbosity"]),
            random_state=seed,
            n_jobs=int(lgbm["n_jobs"]),
            class_weight=None,
        )
    if name == "MLP":
        mlp = settings["mlp"]
        return MLPClassifier(
            hidden_layer_sizes=tuple(int(size) for size in mlp["hidden_layer_sizes"]),
            activation=mlp["activation"],
            solver=mlp["solver"],
            alpha=float(mlp["alpha"]),
            learning_rate_init=float(mlp["learning_rate_init"]),
            max_iter=int(mlp["max_iter"]),
            early_stopping=bool(mlp["early_stopping"]),
            random_state=seed,
        )
    raise ModelingError("E6001", f"不支持的模型: {name}")

def train_and_evaluate(
    cfg: ProjectConfig,
    dataset: ModelingDataset,
    selection: SelectionResult,
    subdir: str = "",
    seed: int | None = None,
    models_dir: Path | None = None,
    model_filename_prefix: str = "",
) -> ModelingResult:
    """在训练集训练全部已配置模型，训练集约登阈值原样用于验证集。"""
    if seed is None:
        seed = int(cfg.raw.get("project", {}).get("random_seed", 42))
    selected = list(selection.selected_features)
    train_matrix = selection.scaler.transform(
        dataset.train[list(selection.input_features)].to_numpy(dtype=float)
    )
    valid_matrix = selection.scaler.transform(
        dataset.valid[list(selection.input_features)].to_numpy(dtype=float)
    )
    input_index = {name: index for index, name in enumerate(selection.input_features)}
    selected_indices = [input_index[name] for name in selected]
    x_train = train_matrix[:, selected_indices]
    x_valid = valid_matrix[:, selected_indices]
    y_train = dataset.train["label"].to_numpy(dtype=int)
    y_valid = dataset.valid["label"].to_numpy(dtype=int)

    metric_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    model_paths: list[Path] = []
    if models_dir is None:
        models_dir = prepare_output_dir(cfg, "models", subdir)
    else:
        models_dir = cfg.ensure_within_work_dir(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    modeling_settings = cfg.raw["modeling"]
    grid_search_enabled = bool(modeling_settings.get("grid_search", False))
    requested_models = modeling_settings["models"]
    for model_name in requested_models:
        model = _model_instance(model_name, cfg, seed)
        best_params = None
        best_cv_auc = np.nan
        try:
            if grid_search_enabled:
                raw_grid = modeling_settings["param_grids"][model_name]
                param_grid = {key: list(values) for key, values in raw_grid.items()}
                if model_name == "MLP" and "hidden_layer_sizes" in param_grid:
                    param_grid["hidden_layer_sizes"] = [
                        tuple(value) if isinstance(value, list) else value
                        for value in param_grid["hidden_layer_sizes"]
                    ]
                inner_cv = StratifiedKFold(
                    n_splits=int(modeling_settings["grid_search_cv_folds"]),
                    shuffle=True,
                    random_state=seed,
                )
                search = GridSearchCV(
                    estimator=model,
                    param_grid=param_grid,
                    scoring=modeling_settings["grid_search_scoring"],
                    cv=inner_cv,
                    n_jobs=int(modeling_settings["grid_search_n_jobs"]),
                    refit=True,
                    error_score="raise",
                )
                search.fit(x_train, y_train)
                model = search.best_estimator_
                best_params = dict(search.best_params_)
                best_cv_auc = float(search.best_score_)
                print(
                    f"[TUNE] {model_name}: best_cv_auc={best_cv_auc:.6f}, "
                    f"params={best_params}"
                )
            else:
                model.fit(x_train, y_train)
        except Exception as exc:  # noqa: BLE001 统一报告模型训练失败
            raise ModelingError("E6001", f"{model_name} 训练失败: {exc}") from exc

        best_params_text = (
            json.dumps(best_params, sort_keys=True, default=str)
            if best_params is not None else ""
        )
        train_probability = model.predict_proba(x_train)[:, 1]
        valid_probability = model.predict_proba(x_valid)[:, 1]
        threshold = youden_threshold(y_train, train_probability)
        train_metric = _metric_row(
            model_name, "train", y_train, train_probability, threshold, len(selected)
        )
        valid_metric = _metric_row(
            model_name, "valid", y_valid, valid_probability, threshold, len(selected)
        )
        for row in (train_metric, valid_metric):
            row["best_params"] = best_params_text
            row["best_cv_auc"] = best_cv_auc
        metric_rows.extend((train_metric, valid_metric))

        for subset, frame, probability in (
            ("train", dataset.train, train_probability),
            ("valid", dataset.valid, valid_probability),
        ):
            prediction_frames.append(pd.DataFrame({
                "model": model_name,
                "ID": frame["ID"].astype(str).to_numpy(),
                "label": frame["label"].to_numpy(dtype=int),
                "split": subset,
                "probability": probability,
                "predicted_label": (probability >= threshold).astype(int),
                "threshold": threshold,
            }))

        bundle = {
            "format_version": 1,
            "model_name": model_name,
            "model": model,
            "scaler": selection.scaler,
            "input_features": list(selection.input_features),
            "selected_features": selected,
            "threshold": threshold,
            "best_params": best_params,
            "best_cv_auc": None if np.isnan(best_cv_auc) else float(best_cv_auc),
        }
        prefix = f"{model_filename_prefix}_" if model_filename_prefix else ""
        path = models_dir / f"{prefix}{model_name.lower()}_model.skops"
        skops_io.dump(bundle, path)
        model_paths.append(path)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    return ModelingResult(metrics=metrics, predictions=predictions, model_paths=tuple(model_paths))


def save_modeling_results(
    cfg: ProjectConfig,
    result: ModelingResult,
    subdir: str = "",
    split_index: int | None = None,
    seed: int | None = None,
) -> tuple[Path, Path]:
    """保存一轮所有模型的指标与病例预测，并写入可选的轮次元数据。"""
    metrics_dir = prepare_output_dir(cfg, "metrics", subdir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "model_metrics.csv"
    predictions_path = metrics_dir / "case_predictions.csv"
    metrics = result.metrics.copy()
    if seed is not None:
        metrics.insert(0, "seed", int(seed))
    if split_index is not None:
        metrics.insert(0, "split", int(split_index))
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig", lineterminator="\n")
    result.predictions.to_csv(
        predictions_path, index=False, encoding="utf-8-sig", lineterminator="\n"
    )
    return metrics_path, predictions_path


def write_metrics_summary(
    cfg: ProjectConfig,
    metric_paths: list[Path] | tuple[Path, ...],
) -> tuple[Path, Path]:
    """合并各轮指标，并按模型和数据集计算均值、样本标准差。"""
    frames = []
    prediction_frames = []
    for path in metric_paths:
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frames.append(frame)

        prediction_path = path.parent / "case_predictions.csv"
        if prediction_path.is_file():
            predictions = pd.read_csv(prediction_path, encoding="utf-8-sig")
            # 原 split 列表示 train/valid；先改名，再把 split 用作重复轮次号。
            predictions = predictions.rename(columns={"split": "dataset"})
            if "split" in frame.columns:
                predictions.insert(0, "split", int(frame["split"].iloc[0]))
            if "seed" in frame.columns:
                insert_at = 1 if "split" in predictions.columns else 0
                predictions.insert(insert_at, "seed", int(frame["seed"].iloc[0]))
            prediction_frames.append(predictions)
    if not frames:
        raise ModelingError("E6002", "没有可汇总的模型指标文件")

    combined = pd.concat(frames, ignore_index=True, sort=False)
    front = [
        column for column in ("split", "seed", "model", "dataset")
        if column in combined.columns
    ]
    remaining = [column for column in combined.columns if column not in front]
    combined = combined[front + remaining]

    metrics_dir = prepare_output_dir(cfg, "metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    all_path = metrics_dir / "model_metrics_all_splits.csv"
    summary_path = metrics_dir / "model_metrics_summary.csv"
    combined.to_csv(all_path, index=False, encoding="utf-8-sig", lineterminator="\n")

    excluded = {"split", "seed", "model", "dataset", "selected_features"}
    numeric_columns = [
        column for column in combined.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(combined[column])
    ]
    rows = []
    for (model_name, dataset_name), group in combined.groupby(
        ["model", "dataset"], sort=True
    ):
        row = {"model": model_name, "dataset": dataset_name}
        if "split" in group.columns:
            row["n_splits"] = int(group["split"].nunique())
        elif "seed" in group.columns:
            row["n_splits"] = int(group["seed"].nunique())
        else:
            row["n_splits"] = 1
        for column in numeric_columns:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            row[f"{column}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{column}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(
        summary_path, index=False, encoding="utf-8-sig", lineterminator="\n"
    )

    all_predictions_path = metrics_dir / "case_predictions_all_splits.csv"
    if prediction_frames:
        all_predictions = pd.concat(prediction_frames, ignore_index=True, sort=False)
        front = [
            column for column in ("split", "seed", "model", "ID", "label", "dataset")
            if column in all_predictions.columns
        ]
        remaining = [column for column in all_predictions.columns if column not in front]
        all_predictions = all_predictions[front + remaining]
        all_predictions.to_csv(
            all_predictions_path,
            index=False,
            encoding="utf-8-sig",
            lineterminator="\n",
        )
    return all_path, summary_path, all_predictions_path
