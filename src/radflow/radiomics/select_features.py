# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""特征筛选：z-score、低方差、Pearson、mRMR 与 LASSO，统计量仅在训练集学习。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, f_classif, f_classif
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from radflow.core.config import ProjectConfig
from radflow.core.output_layout import output_path, prepare_output_dir
from radflow.core.errors import SelectionError

DEFAULT_FEATURE_FILENAME = "features_label1.csv"


def feature_table_path(cfg: ProjectConfig) -> Path:
    """返回 select/train 当前使用的输入特征表路径。"""
    feature_value = cfg.raw["data"].get("feature_csv")
    if feature_value:
        return cfg.resolve(feature_value)
    return output_path(cfg, "features", DEFAULT_FEATURE_FILENAME)


def selection_matrix_filename(cfg: ProjectConfig) -> str:
    """筛选结果沿用输入特征表文件名，避免不同 label/队列共用固定名称。"""
    return feature_table_path(cfg).name


def selection_step_enabled(settings: dict, step: str) -> bool:
    """读取筛选步骤开关；旧配置缺少 steps 或单个键时默认启用。"""
    steps = settings.get("steps", {})
    if isinstance(steps, dict) and step in steps:
        return bool(steps[step])
    return True


def _build_scaler(zscore_enabled: bool) -> StandardScaler:
    """启用时拟合训练集均值和标准差；关闭时使用恒等转换。"""
    if zscore_enabled:
        return StandardScaler()
    return StandardScaler(with_mean=False, with_std=False)


@dataclass
class ModelingDataset:
    """同一批病例的训练/验证数据；feature_columns 不含 ID、label、split。"""

    train: pd.DataFrame
    valid: pd.DataFrame
    feature_columns: tuple[str, ...]
    excluded_feature_count: int = 0
    cohort: pd.DataFrame | None = None

    @property
    def train_ids(self) -> list[str]:
        return self.train["ID"].astype(str).tolist()

    @property
    def valid_ids(self) -> list[str]:
        return self.valid["ID"].astype(str).tolist()


@dataclass(frozen=True)
class CorrelationDrop:
    """高相关步骤中被剔除的列及其首个冲突保留列。"""

    feature: str
    kept_feature: str
    correlation: float


@dataclass
class SelectionResult:
    """一次训练集筛选的全部可复用状态与审计信息。"""

    input_features: tuple[str, ...]
    scaler: StandardScaler
    variance_retained: tuple[str, ...]
    correlation_retained: tuple[str, ...]
    constant_features: tuple[str, ...]
    correlation_drops: tuple[CorrelationDrop, ...]
    selected_features: tuple[str, ...]
    coefficients: dict[str, float]
    best_c: float | None
    excluded_feature_count: int = 0
    mrmr_retained: tuple[str, ...] = ()

    @property
    def selected_count(self) -> int:
        return len(self.selected_features)

def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.is_file():
        raise SelectionError("E5001", f"筛选/建模输入表不存在: {path}")
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except Exception as exc:  # noqa: BLE001 统一转为用户可读业务错误
        raise SelectionError("E5001", f"无法读取 CSV {path.name}: {exc}") from exc


def load_modeling_dataset(
    cfg: ProjectConfig,
    clinical_path: str | Path | None = None,
    feature_path: str | Path | None = None,
) -> ModelingDataset:
    """读取一轮 group 划分与指定特征表，只保留该 group 中的 ID。

    clinical_path 指向 group_N.csv 时直接使用其中的 split/fold 列；未提供时
    使用 data.clinical_csv，若该表没有 split 列则读取旧的共享归属表。
    feature_path 用于多签名独立比较；缺省时使用 data.feature_csv。
    特征表中的额外 ID 不进入分析；group 中缺少特征的 ID 按错误中止。
    """
    data_cfg = cfg.raw["data"]
    id_column = data_cfg["id_column"]
    label_column = data_cfg["label_column"]
    cv_enabled = bool(cfg.raw.get("split", {}).get("cv_enabled", False))
    cohort_path = (
        Path(clinical_path) if clinical_path is not None
        else cfg.resolve(data_cfg["clinical_csv"])
    )
    clinical = _read_csv(cohort_path, dtype={id_column: str}, keep_default_na=False)

    required = {id_column, label_column}
    missing_columns = sorted(required - set(clinical.columns))
    if missing_columns:
        raise SelectionError(
            "E5001",
            f"group/clinical 表缺少必要列: {missing_columns}；实际列为 {list(clinical.columns)}",
        )

    clinical = clinical.copy()
    clinical["ID"] = clinical[id_column].astype(str)
    if clinical["ID"].str.strip().eq("").any():
        raise SelectionError("E5001", "group/clinical 表存在空 ID")

    if "split" not in clinical.columns:
        from radflow.radiomics.data_split import split_output_dir

        assignment_path = split_output_dir(cfg) / "split_assignment.csv"
        assignment = _read_csv(assignment_path, dtype={"ID": str})
        required_assignment = {"ID", "split"}
        if cv_enabled:
            required_assignment.add("fold")
        if not required_assignment.issubset(assignment.columns):
            raise SelectionError(
                "E5001",
                f"split_assignment.csv 缺少必要列: {sorted(required_assignment)}",
            )
        if assignment["ID"].duplicated().any():
            duplicates = assignment.loc[assignment["ID"].duplicated(), "ID"].tolist()[:10]
            raise SelectionError("E5001", f"split_assignment.csv 存在重复 ID: {duplicates}")
        assignment_columns = ["ID", "split"] + (["fold"] if cv_enabled else [])
        assignment = assignment[assignment_columns].rename(columns={"ID": "_assignment_id"})
        clinical = clinical.merge(
            assignment,
            left_on="ID",
            right_on="_assignment_id",
            how="left",
            validate="one_to_one",
            sort=False,
        )

    if label_column != "label":
        clinical["label"] = clinical[label_column]
    clinical["label"] = pd.to_numeric(clinical["label"], errors="coerce")
    if clinical["ID"].duplicated().any():
        duplicates = clinical.loc[clinical["ID"].duplicated(), "ID"].tolist()[:10]
        raise SelectionError("E5001", f"group/clinical 表存在重复 ID: {duplicates}")
    if clinical["label"].isna().any() or not clinical["label"].isin([0, 1]).all():
        raise SelectionError("E5001", "label 只允许数值 0/1，不做自动映射")

    missing_split = clinical["split"].isna() | (clinical["split"].astype(str).str.strip() == "")
    if missing_split.any():
        ids = clinical.loc[missing_split, "ID"].tolist()[:10]
        raise SelectionError("E5001", f"以下病例没有 train/valid 归属: {ids}")
    clinical["split"] = clinical["split"].astype(str)
    unexpected = sorted(set(clinical["split"]) - {"train", "valid"})
    if unexpected:
        raise SelectionError("E5001", f"split 只允许 train/valid，发现: {unexpected}")

    if cv_enabled:
        if "fold" not in clinical.columns:
            raise SelectionError(
                "E5001",
                "cv_enabled=true 时 group_split 或 split_assignment.csv 必须包含 fold 列",
            )
        fold_numeric = pd.to_numeric(clinical["fold"], errors="coerce")
        invalid_fold = fold_numeric.isna() | ~np.isfinite(fold_numeric)
        invalid_fold |= fold_numeric.ne(fold_numeric.round())
        invalid_fold |= clinical["split"].eq("valid") & fold_numeric.ne(0)
        invalid_fold |= clinical["split"].eq("train") & fold_numeric.lt(1)
        if invalid_fold.any():
            ids = clinical.loc[invalid_fold, "ID"].tolist()[:10]
            raise SelectionError("E5001", f"fold 编号缺失或不符合 train>=1/valid=0: {ids}")
        clinical["fold"] = fold_numeric.astype(int)

    feature_file = (
        Path(feature_path) if feature_path is not None else feature_table_path(cfg)
    )
    if not feature_file.is_absolute():
        feature_file = cfg.resolve(str(feature_file))
    features = _read_csv(feature_file, dtype={"ID": str})
    if "ID" not in features.columns:
        raise SelectionError("E5001", f"特征表 {feature_file.name} 缺少 ID 列")
    if features["ID"].isna().any() or features["ID"].str.strip().eq("").any():
        raise SelectionError("E5001", f"特征表 {feature_file.name} 存在空 ID")
    if features["ID"].duplicated().any():
        duplicates = features.loc[features["ID"].duplicated(), "ID"].tolist()[:10]
        raise SelectionError("E5001", f"特征表存在重复 ID: {duplicates}")

    feature_columns = tuple(column for column in features.columns if column != "ID")
    if not feature_columns:
        raise SelectionError("E5001", "特征表除 ID 外没有任何特征列")

    clinical_ids = set(clinical["ID"])
    feature_ids = set(features["ID"])
    missing_features = sorted(clinical_ids - feature_ids)
    if missing_features:
        raise SelectionError(
            "E5001",
            f"group 中有 {len(missing_features)} 个 ID 缺少特征，首个: {missing_features[:10]}",
        )
    excluded_feature_count = len(feature_ids - clinical_ids)

    cohort_columns = ["ID", "label", "split"] + (["fold"] if cv_enabled else [])
    cohort = clinical[cohort_columns].merge(
        features[["ID", *feature_columns]],
        on="ID",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    bad_cells: list[tuple[str, str, str]] = []
    for column in feature_columns:
        numeric = pd.to_numeric(cohort[column], errors="coerce")
        invalid = numeric.isna() | ~np.isfinite(numeric.to_numpy(dtype=float))
        if invalid.any():
            for index in cohort.index[invalid][:10]:
                bad_cells.append((str(cohort.at[index, "ID"]), column, "missing/non-numeric/non-finite"))
        cohort[column] = numeric

    if bad_cells:
        raise SelectionError(
            "E5001",
            f"队列特征表存在 {len(bad_cells)} 个示例无效值（最多显示 10 个）: {bad_cells}",
        )

    cohort["label"] = cohort["label"].astype(int)
    train = cohort.loc[cohort["split"] == "train"].copy().reset_index(drop=True)
    valid = cohort.loc[cohort["split"] == "valid"].copy().reset_index(drop=True)
    for name, frame in (("train", train), ("valid", valid)):
        counts = frame["label"].value_counts().to_dict()
        if len(frame) == 0 or set(counts) != {0, 1}:
            raise SelectionError(
                "E5001", f"{name} 必须同时包含阴性和阳性；当前类别计数: {counts}"
            )

    return ModelingDataset(
        train=train,
        valid=valid,
        feature_columns=feature_columns,
        excluded_feature_count=excluded_feature_count,
        cohort=cohort,
    )


def _mrmr_rank(
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: tuple[str, ...],
    n_features: int,
) -> tuple[tuple[str, ...], np.ndarray]:
    """按训练集 F 相关性与绝对 Pearson 冗余度执行确定性的 mRMR 排序。"""
    feature_count = x_train.shape[1]
    target_count = min(int(n_features), feature_count)
    relevance = np.asarray(f_classif(x_train, y_train)[0], dtype=float)
    if relevance.shape != (feature_count,) or not np.isfinite(relevance).all():
        raise SelectionError(
            "E5002",
            "训练集 mRMR 相关性评分含非有限值，请检查特征方差，或开启低方差筛选",
        )

    if feature_count == 1:
        redundancy_matrix = np.ones((1, 1), dtype=float)
    else:
        redundancy_matrix = np.corrcoef(x_train, rowvar=False)
    if not np.isfinite(redundancy_matrix).all():
        raise SelectionError(
            "E5002",
            "训练集 mRMR 冗余度矩阵含非有限值，请检查特征方差，或开启低方差筛选",
        )

    remaining = list(range(feature_count))
    selected_indices = [int(np.argmax(relevance))]
    remaining.remove(selected_indices[0])
    while len(selected_indices) < target_count:
        candidates = np.asarray(remaining, dtype=int)
        mean_redundancy = np.abs(
            redundancy_matrix[np.ix_(candidates, selected_indices)]
        ).mean(axis=1)
        scores = relevance[candidates] - mean_redundancy
        # candidates 始终保持原始列序，np.argmax 的首个最大值保证并列时可复现。
        best_index = int(candidates[int(np.argmax(scores))])
        selected_indices.append(best_index)
        remaining.remove(best_index)

    indices = np.asarray(selected_indices, dtype=int)
    return tuple(feature_names[index] for index in indices), indices


def run_selection(
    cfg: ProjectConfig,
    dataset: ModelingDataset | None = None,
    seed: int | None = None,
) -> SelectionResult:
    """在训练集上按配置依次执行 z-score、低方差、Pearson、mRMR 与 LASSO。"""
    data = dataset or load_modeling_dataset(cfg)
    settings = cfg.raw["selection"]
    zscore_enabled = selection_step_enabled(settings, "zscore")
    variance_enabled = selection_step_enabled(settings, "variance")
    pearson_enabled = selection_step_enabled(settings, "pearson")
    mrmr_enabled = selection_step_enabled(settings, "mrmr")
    lasso_enabled = selection_step_enabled(settings, "lasso")
    if seed is None:
        seed = int(cfg.raw.get("project", {}).get("random_seed", 42))
    features = list(data.feature_columns)

    x_train = data.train[features].to_numpy(dtype=float)
    y_train = data.train["label"].to_numpy(dtype=int)

    scaler = _build_scaler(zscore_enabled)
    x_scaled = scaler.fit_transform(x_train)

    if variance_enabled:
        variance_selector = VarianceThreshold(threshold=float(settings["variance_threshold"]))
        x_variable = variance_selector.fit_transform(x_scaled)
        variance_mask = variance_selector.get_support()
        variance_retained = tuple(name for name, keep in zip(features, variance_mask) if keep)
        constant_features = tuple(name for name, keep in zip(features, variance_mask) if not keep)
        if x_variable.shape[1] == 0:
            raise SelectionError("E5002", "低方差筛选后没有剩余特征；不会自动放宽阈值")
    else:
        x_variable = x_scaled
        variance_retained = tuple(features)
        constant_features = ()

    correlation_drops: list[CorrelationDrop] = []
    if pearson_enabled:
        if x_variable.shape[1] == 1:
            correlation = np.ones((1, 1), dtype=float)
        else:
            correlation = np.corrcoef(x_variable, rowvar=False)
        if not np.isfinite(correlation).all():
            raise SelectionError(
                "E5002",
                "训练集 Pearson 相关矩阵含非有限值，请检查特征方差，或开启低方差筛选",
            )

        threshold = float(settings["corr_threshold"])
        retained_indices: list[int] = []
        for index in range(x_variable.shape[1]):
            conflicts = []
            if retained_indices:
                values = np.abs(correlation[index, retained_indices])
                conflicts = np.flatnonzero(values > threshold).tolist()
            if conflicts:
                kept_position = retained_indices[conflicts[0]]
                kept_name = variance_retained[kept_position]
                correlation_drops.append(CorrelationDrop(
                    feature=variance_retained[index],
                    kept_feature=kept_name,
                    correlation=float(correlation[index, kept_position]),
                ))
                continue
            retained_indices.append(index)

        correlation_retained = tuple(variance_retained[index] for index in retained_indices)
        if not retained_indices:
            raise SelectionError("E5002", "Pearson 高相关筛选后没有剩余特征")
        x_corr = x_variable[:, retained_indices]
    else:
        correlation_retained = variance_retained
        x_corr = x_variable

    if mrmr_enabled:
        mrmr_retained, mrmr_indices = _mrmr_rank(
            x_corr,
            y_train,
            correlation_retained,
            int(settings.get("mrmr_n_features", 15)),
        )
        x_mrmr = x_corr[:, mrmr_indices]
    else:
        mrmr_retained = correlation_retained
        x_mrmr = x_corr

    if lasso_enabled:
        cv = StratifiedKFold(
            n_splits=int(settings["lasso_cv_folds"]),
            shuffle=True,
            random_state=seed,
        )
        lasso = LogisticRegressionCV(
            Cs=int(settings["lasso_cv_points"]),
            cv=cv,
            penalty="l1",
            solver="liblinear",
            scoring="roc_auc",
            max_iter=5000,
            random_state=seed,
            refit=True,
            class_weight=None,
            n_jobs=1,
        )
        lasso.fit(x_mrmr, y_train)
        coefficients = lasso.coef_.reshape(-1)
        coef_threshold = float(settings["coef_threshold"])
        selected_indices = np.flatnonzero(np.abs(coefficients) > coef_threshold)
        if selected_indices.size == 0:
            raise SelectionError("E5003", "LASSO 后没有非零特征；不会自动放宽系数阈值")

        selected_features = tuple(mrmr_retained[index] for index in selected_indices)
        selected_coefficients = {
            mrmr_retained[index]: float(coefficients[index])
            for index in selected_indices
        }
        best_c = float(np.asarray(lasso.C_).reshape(-1)[0])
    else:
        selected_features = mrmr_retained
        selected_coefficients = {}
        best_c = None

    return SelectionResult(
        input_features=tuple(features),
        scaler=scaler,
        variance_retained=variance_retained,
        correlation_retained=correlation_retained,
        constant_features=constant_features,
        correlation_drops=tuple(correlation_drops),
        selected_features=selected_features,
        coefficients=selected_coefficients,
        best_c=best_c,
        excluded_feature_count=data.excluded_feature_count,
        mrmr_retained=mrmr_retained,
    )


def _selected_matrix(result: SelectionResult, frame: pd.DataFrame) -> pd.DataFrame:
    """把指定病例表转换为仅含最终入选特征的标准化矩阵。"""
    input_features = list(result.input_features)
    raw = frame[input_features].to_numpy(dtype=float)
    scaled = result.scaler.transform(raw)
    input_index = {name: index for index, name in enumerate(input_features)}
    indices = [input_index[name] for name in result.selected_features]
    matrix = pd.DataFrame(
        scaled[:, indices],
        columns=list(result.selected_features),
    )
    matrix.index = pd.Index(frame["ID"].astype(str).tolist(), name="ID")
    return matrix


def save_selection(
    cfg: ProjectConfig,
    dataset: ModelingDataset,
    result: SelectionResult,
    subdir: str = "",
) -> Path:
    """写出训练集和验证集全部样本的最终入选特征矩阵。

    所有样本都使用训练集拟合的 scaler 转换；cohort 存在时保持 group 表原顺序，
    否则按训练集、验证集顺序合并。不生成清单 JSON 或额外状态文件。
    """
    selection_dir = prepare_output_dir(cfg, "selection", subdir)
    selection_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = selection_dir / selection_matrix_filename(cfg)
    if dataset.cohort is not None:
        export_frame = dataset.cohort
    else:
        export_frame = pd.concat(
            [dataset.train, dataset.valid], ignore_index=True, sort=False
        )
    matrix = _selected_matrix(result, export_frame)
    matrix.to_csv(
        matrix_path,
        index=True,
        index_label="ID",
        encoding="utf-8-sig",
        lineterminator="\n",
    )
    return matrix_path


def load_selected_features(
    cfg: ProjectConfig,
    dataset: ModelingDataset,
    subdir: str = "",
) -> SelectionResult:
    """只读取筛选 CSV 的表头作为入选特征，不读取或核对数据行。

    单独执行 train 时，按 z-score 开关从同一训练集重建转换器；这里不重新
    执行低方差、Pearson、mRMR 或 LASSO 筛选。
    """
    matrix_path = output_path(cfg, "selection", subdir, selection_matrix_filename(cfg))
    if not matrix_path.is_file():
        raise SelectionError(
            "E5001",
            f"最终特征矩阵不存在: {matrix_path}；请先执行 select，再执行 train",
        )
    try:
        matrix = pd.read_csv(
            matrix_path,
            encoding="utf-8-sig",
            index_col=0,
            nrows=0,
        )
    except Exception as exc:  # noqa: BLE001 统一转为用户可读错误
        raise SelectionError("E5001", f"无法读取最终特征矩阵 {matrix_path.name}: {exc}") from exc

    selected = tuple(str(column) for column in matrix.columns)
    if not selected or len(set(selected)) != len(selected):
        raise SelectionError("E5001", "最终特征矩阵必须包含至少一个不重复的特征列")
    missing = sorted(set(selected) - set(dataset.feature_columns))
    if missing:
        raise SelectionError("E5001", f"最终特征矩阵中的特征不在当前特征表中: {missing[:10]}")

    input_features = list(dataset.feature_columns)
    zscore_enabled = selection_step_enabled(cfg.raw["selection"], "zscore")
    scaler = _build_scaler(zscore_enabled)
    scaler.fit(dataset.train[input_features].to_numpy(dtype=float))
    return SelectionResult(
        input_features=tuple(input_features),
        scaler=scaler,
        variance_retained=selected,
        correlation_retained=selected,
        constant_features=(),
        correlation_drops=(),
        selected_features=selected,
        coefficients={},
        best_c=None,
        excluded_feature_count=dataset.excluded_feature_count,
        mrmr_retained=selected,
    )
