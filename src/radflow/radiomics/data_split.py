# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""临床信息关联、共享分层划分与可选交叉验证（T4.1–T4.3）。

设计口径（spec v0.7 / D4-1）：
    - 多个 ROI label 共用同一份 train/valid/fold 归属；
    - 临床结局只接受 0/1，1 为阳性，不做取值映射；
    - 关联问题写入 split.output_dir/clinical_issues.csv，错误一律中止；
    - 有 group 时按病人分组整体划分，无 group 时一个 ID 即一个病人；
    - CV 只在固定训练集内分折，验证集 fold=0，训练集 fold=1…K。
"""
from __future__ import annotations

import csv
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from radflow.core.config import ProjectConfig
from radflow.core.output_layout import output_path
from radflow.core.errors import SplitError
from radflow.radiomics.failures import ensure_downstream_allowed, read_failures

ASSIGNMENT_FILENAME = "split_assignment.csv"
ISSUES_FILENAME = "clinical_issues.csv"
ISSUE_COLUMNS = ("severity", "case_id", "roi_label", "issue_type", "details")
_FEATURE_FILE_RE = re.compile(r"^features_label(.+)\.csv$")


@dataclass(frozen=True)
class ClinicalIssue:
    """一条临床/特征关联问题；severity 为 error 或 info。"""

    severity: str
    case_id: str
    roi_label: str
    issue_type: str
    details: str

    def as_row(self) -> dict[str, str]:
        """转换为英文列名的 CSV 行。"""
        return {
            "severity": self.severity,
            "case_id": self.case_id,
            "roi_label": self.roi_label,
            "issue_type": self.issue_type,
            "details": self.details,
        }


@dataclass
class FeatureTableData:
    """一个 ROI label 的已校验特征表。"""

    label_token: str
    path: Path
    frame: pd.DataFrame
    feature_columns: list[str]

    @property
    def ids(self) -> list[str]:
        """按当前表顺序返回病例 ID。"""
        return self.frame["ID"].astype(str).tolist()


@dataclass(frozen=True)
class ModelingTable:
    """一个 ROI label 的关联建模表产物。"""

    label: str
    path: Path
    rows: int
    feature_count: int


@dataclass(frozen=True)
class SplitResult:
    """一次 split 运行的产物与计数。"""

    assignment_path: Path
    issues_path: Path
    modeling_tables: tuple[ModelingTable, ...]
    train_count: int
    valid_count: int
    cv_enabled: bool
    cv_folds: int | None
    warnings: tuple[str, ...]
    split_index: int | None = None
    seed: int | None = None


@dataclass(frozen=True)
class SplitFile:
    """一轮划分文件及其对应的输出子目录和随机种子。"""

    index: int
    seed: int
    path: Path
    subdir: str


def _issue(
    issues: list[ClinicalIssue],
    issue_type: str,
    details: str,
    case_id: str = "",
    roi_label: str = "",
    severity: str = "error",
) -> None:
    """追加一条问题记录。"""
    issues.append(ClinicalIssue(
        severity=severity,
        case_id=str(case_id),
        roi_label=str(roi_label),
        issue_type=issue_type,
        details=details,
    ))


def write_clinical_issues(path: Path, issues: Iterable[ClinicalIssue]) -> Path:
    """覆盖写出临床关联问题清单；零问题也保留表头。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ISSUE_COLUMNS)
        writer.writeheader()
        for item in issues:
            writer.writerow(item.as_row())
    return path


def _raise_association_error(
    split_dir: Path,
    issues: list[ClinicalIssue],
    prefix: str = "临床表与特征表关联核对失败",
) -> None:
    """保存全部关联问题后抛出统一 E4001。"""
    issue_path = write_clinical_issues(split_dir / ISSUES_FILENAME, issues)
    errors = [item for item in issues if item.severity == "error"]
    first = errors[0] if errors else None
    detail = (
        f"；首个问题：{first.case_id or first.roi_label or first.issue_type} "
        f"{first.details}" if first is not None else ""
    )
    raise SplitError(
        "E4001",
        f"{prefix}，共 {len(errors)} 个错误{detail}。"
        f"请查看临床关联问题清单 {issue_path}，修正后重跑 split；"
        "系统不会静默丢弃任何病例",
    )


def _label_sort_key(token: str) -> tuple[int, float | str]:
    """让 label1、label2、label10 按数值排序，非数字 token 排在后面。"""
    try:
        return (0, float(token))
    except ValueError:
        return (1, token)


def discover_feature_tables(feature_dir: Path) -> list[Path]:
    """发现 features/features_labelN.csv，并按 label 数值排序。"""
    matches: list[tuple[str, Path]] = []
    if not feature_dir.is_dir():
        return []
    for path in feature_dir.iterdir():
        if not path.is_file():
            continue
        match = _FEATURE_FILE_RE.fullmatch(path.name)
        if match:
            matches.append((match.group(1), path))
    return [path for _, path in sorted(matches, key=lambda item: _label_sort_key(item[0]))]


def _read_feature_table(
    path: Path,
    issues: list[ClinicalIssue],
) -> FeatureTableData | None:
    """读取并基础校验一张特征表；错误写入问题清单。"""
    match = _FEATURE_FILE_RE.fullmatch(path.name)
    label_token = match.group(1) if match else path.stem
    try:
        df = pd.read_csv(
            path,
            dtype={"ID": str},
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    except Exception as exc:  # noqa: BLE001 统一转为用户可读关联错误
        _issue(issues, "feature_table_unreadable", f"{path.name}: {exc}",
               roi_label=label_token)
        return None

    if df.columns.duplicated().any():
        duplicated = df.columns[df.columns.duplicated()].tolist()
        _issue(issues, "duplicate_feature_columns", f"重复列: {duplicated}",
               roi_label=label_token)
    if "ID" not in df.columns:
        _issue(issues, "missing_feature_id_column", "特征表缺少 ID 列",
               roi_label=label_token)
        return None

    ids = df["ID"].astype(str).tolist()
    if any(not case_id.strip() for case_id in ids):
        _issue(issues, "empty_feature_id", "特征表存在空 ID", roi_label=label_token)
    counts = Counter(case_id for case_id in ids if case_id.strip())
    for case_id, count in sorted(counts.items()):
        if count > 1:
            _issue(issues, "duplicate_feature_id",
                   f"ID 在特征表中出现 {count} 次", case_id=case_id,
                   roi_label=label_token)

    feature_columns = [column for column in df.columns if column != "ID"]
    if not feature_columns:
        _issue(issues, "no_feature_columns", "特征表除 ID 外没有任何特征列",
               roi_label=label_token)
    for column in feature_columns:
        numeric = pd.to_numeric(df[column], errors="coerce")
        if numeric.isna().any():
            bad_rows = df.index[numeric.isna()].tolist()[:10]
            _issue(
                issues,
                "non_numeric_or_missing_feature",
                f"特征列 {column} 在数据行 {bad_rows} 为空或不是数值",
                roi_label=label_token,
            )
        df[column] = numeric

    return FeatureTableData(
        label_token=label_token,
        path=path,
        frame=df,
        feature_columns=feature_columns,
    )


def _read_clinical(
    cfg: ProjectConfig,
    split_dir: Path,
    issues: list[ClinicalIssue],
) -> tuple[pd.DataFrame, str, str, str | None] | None:
    """读取临床表并校验关键列；结构错误时记录并抛出 E4001。"""
    data_cfg = cfg.raw["data"]
    clinical_value = data_cfg.get("clinical_csv")
    if not clinical_value:
        _issue(issues, "clinical_path_missing",
               "配置 data.clinical_csv 为空；split 前必须提供临床表")
        _raise_association_error(split_dir, issues)

    clinical_path = cfg.resolve(clinical_value)
    if not clinical_path.is_file():
        _issue(issues, "clinical_table_missing",
               f"临床表不存在: {clinical_path.name}；请检查 data.clinical_csv")
        _raise_association_error(split_dir, issues)

    try:
        clinical = pd.read_csv(
            clinical_path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    except Exception as exc:  # noqa: BLE001 统一转为用户可读关联错误
        _issue(issues, "clinical_table_unreadable", f"临床表读取失败: {exc}")
        _raise_association_error(split_dir, issues)

    id_column = data_cfg["id_column"]
    label_column = data_cfg["label_column"]
    missing_columns = [
        column for column in (id_column, label_column)
        if column not in clinical.columns
    ]
    if id_column == label_column:
        missing_columns.append("ID/结局列不能是同一列")
    if missing_columns:
        _issue(
            issues,
            "missing_clinical_columns",
            f"缺少关键列或列配置冲突: {missing_columns}；实际列为 {list(clinical.columns)}",
        )
        _raise_association_error(split_dir, issues)

    group_column = data_cfg.get("group_column") or None
    if group_column and group_column not in clinical.columns:
        # 按 spec v0.7：配置的 group 列不存在时允许退化为一个 ID 一个病人，
        # 但必须显著提示，不能静默忽略用户可能存在的分组配置拼写错误。
        group_column = None
    return clinical, id_column, label_column, group_column


def _build_clinical_records(
    clinical: pd.DataFrame,
    id_column: str,
    label_column: str,
    group_column: str | None,
    issues: list[ClinicalIssue],
) -> tuple[dict[str, int], dict[str, str], set[str], list[str]]:
    """校验逐行 ID/结局/分组，返回标签、分组、全部 ID 与警告。"""
    warnings: list[str] = []
    if group_column is None:
        warnings.append("未找到可用的病人 group 列，将按一个病例 ID 即一个病人划分")

    raw_ids = clinical[id_column].astype(str).tolist()
    id_counts = Counter(case_id for case_id in raw_ids if case_id.strip())
    for case_id, count in sorted(id_counts.items()):
        if count > 1:
            _issue(issues, "duplicate_clinical_id",
                   f"临床 ID 出现 {count} 次，主键必须唯一", case_id=case_id)

    labels_by_id: dict[str, int] = {}
    groups_by_id: dict[str, str] = {}
    labels_by_group: dict[str, set[int]] = defaultdict(set)

    for index, row in clinical.iterrows():
        excel_row = int(index) + 2
        case_id = str(row[id_column])
        raw_label = str(row[label_column])
        if not case_id.strip():
            _issue(issues, "empty_clinical_id", f"临床表第 {excel_row} 行 ID 为空")
            continue

        label_value: int | None = None
        try:
            numeric = float(raw_label)
            if math.isfinite(numeric) and numeric in (0.0, 1.0):
                label_value = int(numeric)
        except ValueError:
            label_value = None
        if label_value is None:
            _issue(
                issues,
                "invalid_binary_label",
                f"临床表第 {excel_row} 行结局为 {raw_label!r}；"
                "v0.1 仅接受 0/1，其中 1 为阳性，不做自动映射",
                case_id=case_id,
            )
            continue

        group = case_id
        if group_column is not None:
            group = str(row[group_column])
            if not group.strip():
                _issue(issues, "empty_group",
                       f"临床表第 {excel_row} 行 group 为空", case_id=case_id)
                continue

        labels_by_id[case_id] = label_value
        groups_by_id[case_id] = group
        labels_by_group[group].add(label_value)

    for group, labels in sorted(labels_by_group.items()):
        if len(labels) > 1:
            members = sorted(
                case_id for case_id, value in groups_by_id.items()
                if value == group
            )
            _issue(
                issues,
                "mixed_label_within_group",
                f"同一病人分组 {group!r} 同时含结局 {sorted(labels)}；"
                f"组内 ID: {members}",
            )

    all_clinical_ids = {case_id for case_id in raw_ids if case_id.strip()}
    return labels_by_id, groups_by_id, all_clinical_ids, warnings


def _valid_count(n_units: int, train_ratio: float) -> int:
    """验证集例数按四舍五入计算，并保证训练/验证两侧至少各一个单元。"""
    target = math.floor(n_units * (1.0 - train_ratio) + 0.5)
    return min(n_units - 1, max(1, target))


def _shuffled(items: list[str], seed: int, salt: int) -> list[str]:
    """使用稳定种子打乱单元顺序，不依赖 Python 哈希随机化。"""
    result = list(items)
    random.Random(seed + salt).shuffle(result)
    return result


def _make_assignment(
    case_ids: list[str],
    labels_by_id: dict[str, int],
    groups_by_id: dict[str, str],
    train_ratio: float,
    stratify: bool,
    seed: int,
    cv_enabled: bool,
    cv_folds: int,
) -> pd.DataFrame:
    """生成共享 ID 归属；group 是不可拆分的最小划分单元。"""
    group_label: dict[str, int] = {}
    group_members: dict[str, list[str]] = defaultdict(list)
    for case_id in case_ids:
        group = groups_by_id[case_id]
        group_members[group].append(case_id)
        group_label[group] = labels_by_id[case_id]

    groups_by_class: dict[int, list[str]] = {0: [], 1: []}
    for group, label in group_label.items():
        groups_by_class[label].append(group)
    for label in (0, 1):
        groups_by_class[label].sort()
        if len(groups_by_class[label]) < 2:
            raise SplitError(
                "E4002",
                f"结局 {label}（{'阳性' if label == 1 else '阴性'}）只有 "
                f"{len(groups_by_class[label])} 个可划分病人组；"
                "训练集与验证集必须各含至少 1 个病人组。请增加病例或检查 group/label 列，"
                "系统不会自动重抽",
            )

    valid_groups: set[str] = set()
    if stratify:
        for label in (0, 1):
            units = groups_by_class[label]
            n_valid = _valid_count(len(units), train_ratio)
            shuffled = _shuffled(units, seed, 1009 + label)
            valid_groups.update(shuffled[:n_valid])
    else:
        all_groups = sorted(group_label)
        n_valid = _valid_count(len(all_groups), train_ratio)
        shuffled = _shuffled(all_groups, seed, 1013)
        valid_groups.update(shuffled[:n_valid])

    split_by_id = {
        case_id: ("valid" if groups_by_id[case_id] in valid_groups else "train")
        for case_id in case_ids
    }

    train_groups_by_class: dict[int, list[str]] = {0: [], 1: []}
    for group, label in group_label.items():
        if group not in valid_groups:
            train_groups_by_class[label].append(group)

    fold_by_id: dict[str, int] = {case_id: 0 for case_id in case_ids}
    if cv_enabled:
        for label in (0, 1):
            units = sorted(train_groups_by_class[label])
            if len(units) < cv_folds:
                raise SplitError(
                    "E4002",
                    f"训练集中结局 {label}（{'阳性' if label == 1 else '阴性'}）只有 "
                    f"{len(units)} 个病人组，少于 cv_folds={cv_folds}，"
                    "无法保证每一折都含该类别。请增加病例、减小 cv_folds 或调整 train_ratio；"
                    "系统不会自动重抽",
                )
            shuffled = _shuffled(units, seed, 7907 + label)
            for index, group in enumerate(shuffled):
                fold = index % cv_folds + 1
                for case_id in group_members[group]:
                    fold_by_id[case_id] = fold

    rows = []
    for case_id in sorted(case_ids):
        row = {"ID": case_id, "split": split_by_id[case_id]}
        if cv_enabled:
            row["fold"] = fold_by_id[case_id]
        rows.append(row)
    assignment = pd.DataFrame(rows)

    for subset in ("train", "valid"):
        subset_ids = [case_id for case_id in case_ids if split_by_id[case_id] == subset]
        counts = Counter(labels_by_id[case_id] for case_id in subset_ids)
        if any(counts[label] == 0 for label in (0, 1)):
            raise SplitError(
                "E4002",
                f"按当前划分，{subset} 缺少阴性或阳性病例（计数："
                f"阴性={counts[0]}，阳性={counts[1]}）。请调整 train_ratio、group 或数据；"
                "系统不会自动重抽",
            )
    if cv_enabled:
        for fold in range(1, cv_folds + 1):
            fold_ids = [
                case_id for case_id in case_ids
                if split_by_id[case_id] == "train" and fold_by_id[case_id] == fold
            ]
            counts = Counter(labels_by_id[case_id] for case_id in fold_ids)
            if any(counts[label] == 0 for label in (0, 1)):
                raise SplitError(
                    "E4002",
                    f"CV 第 {fold} 折缺少阴性或阳性病例（计数："
                    f"阴性={counts[0]}，阳性={counts[1]}）。请减小 cv_folds 或增加数据",
                )
    return assignment


def _validate_label_subsets(
    tables: list[FeatureTableData],
    assignment: pd.DataFrame,
    labels_by_id: dict[str, int],
    cv_enabled: bool,
    cv_folds: int | None,
) -> None:
    """逐 ROI label 检查实际可用病例是否仍满足两侧及 CV 折的类别要求。"""
    errors: list[str] = []
    indexed = assignment.set_index("ID", drop=False)
    for table in tables:
        # 特征表可以包含 group 队列之外的 ID；共享归属只覆盖 group 队列。
        ids = [case_id for case_id in table.ids if case_id in labels_by_id]
        missing_assignment = [case_id for case_id in ids if case_id not in indexed.index]
        if missing_assignment:
            errors.append(
                f"label {table.label_token} 有 {len(missing_assignment)} 个病例没有共享归属"
            )
            continue
        subset = indexed.loc[ids]
        for split_name in ("train", "valid"):
            split_ids = subset.loc[subset["split"] == split_name, "ID"].tolist()
            counts = Counter(labels_by_id[case_id] for case_id in split_ids)
            if counts[0] == 0 or counts[1] == 0:
                errors.append(
                    f"label {table.label_token} 的 {split_name} 缺少类别"
                    f"（阴性={counts[0]}，阳性={counts[1]}，例数={len(split_ids)}）"
                )
        if cv_enabled:
            for fold in range(1, int(cv_folds) + 1):
                fold_ids = subset.loc[subset["fold"] == fold, "ID"].tolist()
                counts = Counter(labels_by_id[case_id] for case_id in fold_ids)
                if counts[0] == 0 or counts[1] == 0:
                    errors.append(
                        f"label {table.label_token} 的 CV 第 {fold} 折缺少类别"
                        f"（阴性={counts[0]}，阳性={counts[1]}）"
                    )
    if errors:
        raise SplitError(
            "E4002",
            "逐 label 可用病例校验失败：" + "；".join(errors)
            + "。共享划分不会为某个 label 单独重抽；请调整数据、train_ratio 或 cv_folds",
        )


def _build_modeling_frames(
    tables: list[FeatureTableData],
    assignment: pd.DataFrame,
    labels_by_id: dict[str, int],
    label_column: str,
    cv_enabled: bool,
) -> list[tuple[FeatureTableData, pd.DataFrame]]:
    """把每个 label 的特征、结局与共享归属连接成建模表。"""
    if label_column in {"ID", "split", "fold"}:
        raise SplitError(
            "E4001",
            f"临床结局列名 {label_column!r} 与建模表保留列冲突；"
            "请修改 data.label_column",
        )
    assignment_columns = ["ID", "split"] + (["fold"] if cv_enabled else [])
    assignment_small = assignment[assignment_columns]
    outputs: list[tuple[FeatureTableData, pd.DataFrame]] = []

    for table in tables:
        if label_column in table.feature_columns:
            raise SplitError(
                "E4001",
                f"label {table.label_token} 的特征表已有与结局列同名的特征 "
                f"{label_column!r}，无法无歧义合并；请修改 data.label_column",
            )
        merged = table.frame.merge(
            assignment_small,
            on="ID",
            how="left",
            validate="one_to_one",
            sort=False,
        )
        if merged["split"].isna().any():
            missing = merged.loc[merged["split"].isna(), "ID"].tolist()
            raise SplitError("E4001", f"label {table.label_token} 存在无归属病例: {missing}")
        merged.insert(1, label_column, merged["ID"].map(labels_by_id).astype(int))
        front = ["ID", label_column, "split"] + (["fold"] if cv_enabled else [])
        ordered = merged[front + table.feature_columns].sort_values("ID").reset_index(drop=True)
        outputs.append((table, ordered))
    return outputs



def split_output_dir(cfg: ProjectConfig) -> Path:
    """返回逐轮 group CSV 与关联问题清单的写出目录。"""
    value = cfg.raw.get("split", {}).get("output_dir")
    if value:
        return cfg.resolve(str(value))
    return cfg.resolve("./data/split")


def discover_split_files(cfg: ProjectConfig) -> tuple[SplitFile, ...]:
    """发现 group_N.csv；没有逐轮文件时回退到 data.clinical_csv。"""
    base_seed = int(cfg.raw.get("project", {}).get("random_seed", 42))
    directory = split_output_dir(cfg)
    found: list[tuple[int, Path]] = []
    if directory.is_dir():
        for path in directory.iterdir():
            match = re.fullmatch(r"group_(\d+)\.csv", path.name)
            if path.is_file() and match:
                found.append((int(match.group(1)), path))
    if found:
        split_cfg = cfg.raw.get("split", {})
        expected = 1 if bool(split_cfg.get("cv_enabled", False)) else int(
            split_cfg.get("repeats", len(found))
        )
        found_indices = {index for index, _ in found}
        missing = [index for index in range(1, expected + 1) if index not in found_indices]
        if missing:
            raise SplitError(
                "E4003",
                f"data/split 缺少配置要求的划分文件 {missing}；请先重新执行 split",
            )
        return tuple(
            SplitFile(
                index=index,
                seed=base_seed + index - 1,
                path=path,
                subdir=f"split_{index}",
            )
            for index, path in sorted(found)
            if index <= expected
        )

    clinical_value = cfg.raw["data"].get("clinical_csv")
    clinical_path = (
        cfg.resolve(str(clinical_value)) if clinical_value
        else split_output_dir(cfg) / ASSIGNMENT_FILENAME
    )
    return (SplitFile(index=1, seed=base_seed, path=clinical_path, subdir=""),)


def run_split_batch(
    cfg: ProjectConfig,
    allow_failed_cases: bool = False,
) -> list[SplitResult]:
    """按 group 队列执行一次或多次独立分层划分。

    每轮使用 base_seed + 轮次序号 - 1，并写出 group_N.csv。CV 开启时
    只执行一轮，在该轮训练集内部生成 fold，不与重复划分叠加。
    """
    ensure_downstream_allowed(cfg.work_dir, allow_failed_cases)

    data_cfg = cfg.raw["data"]
    split_cfg = cfg.raw["split"]
    base_seed = int(cfg.raw.get("project", {}).get("random_seed", 42))
    train_ratio = float(split_cfg["train_ratio"])
    stratify = bool(split_cfg["stratify_by_label"])
    cv_enabled = bool(split_cfg["cv_enabled"])
    cv_folds = int(split_cfg["cv_folds"]) if cv_enabled else None

    # 旧的直接 ProjectConfig 测试配置没有新增字段；保持其单次运行和旧产物。
    legacy_single = "repeats" not in split_cfg and "output_dir" not in split_cfg
    repeats = 1 if cv_enabled else int(split_cfg.get("repeats", 1 if legacy_single else 10))
    if repeats < 1:
        raise SplitError("E4002", "split.repeats 必须是 >=1 的整数")

    issues_dir = split_output_dir(cfg)
    issues_dir.mkdir(parents=True, exist_ok=True)
    output_dir = split_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    issues: list[ClinicalIssue] = []

    explicit_feature = data_cfg.get("feature_csv")
    if explicit_feature:
        feature_paths = [cfg.resolve(str(explicit_feature))]
    else:
        feature_dir = output_path(cfg, "features")
        feature_paths = discover_feature_tables(feature_dir)
        if not feature_paths:
            raise SplitError(
                "E4003",
                f"在 {feature_dir} 未找到 features_labelN.csv；"
                "请先成功执行 extract，或配置 data.feature_csv",
            )

    clinical_info = _read_clinical(cfg, issues_dir, issues)
    assert clinical_info is not None
    clinical, id_column, label_column, configured_group_column = clinical_info

    tables: list[FeatureTableData] = []
    for path in feature_paths:
        table = _read_feature_table(path, issues)
        if table is not None:
            tables.append(table)

    labels_by_id, groups_by_id, clinical_ids, warnings = _build_clinical_records(
        clinical=clinical,
        id_column=id_column,
        label_column=label_column,
        group_column=configured_group_column,
        issues=issues,
    )

    all_feature_ids: set[str] = set()
    for table in tables:
        all_feature_ids.update(table.ids)

    failure_rows = read_failures(cfg.work_dir)
    known_failed_ids = {row.get("case_id", "") for row in failure_rows}
    if allow_failed_cases:
        for row in failure_rows:
            _issue(
                issues,
                "excluded_known_failure",
                "已通过 --allow-failed-cases 显式放行；该病例-label 不进入对应建模表",
                case_id=row.get("case_id", ""),
                roi_label=row.get("label", ""),
                severity="info",
            )

    for case_id in sorted(clinical_ids - all_feature_ids):
        if allow_failed_cases and case_id in known_failed_ids:
            continue
        _issue(
            issues,
            "clinical_id_without_features",
            "group 中的 ID 不在任何特征表中，也不是已放行的已知提取失败病例",
            case_id=case_id,
        )

    if legacy_single:
        # 旧版单轮配置保留逐 ID 审计；新的 group_N 模式只在终端汇总排除数量。
        for case_id in sorted(all_feature_ids - clinical_ids):
            _issue(
                issues,
                "missing_clinical_record",
                "特征病例不在 group 中；旧版单轮模式仅记录该排除信息",
                case_id=case_id,
                severity="info",
            )

    if any(item.severity == "error" for item in issues):
        _raise_association_error(issues_dir, issues)

    excluded_feature_count = len(all_feature_ids - clinical_ids)
    if excluded_feature_count:
        warnings.append(
            f"特征表中有 {excluded_feature_count} 个 ID 不在 group 中；"
            "它们不进入划分和建模，group 内病例全部保留"
        )

    # group 是分析队列；放行的已知失败病例没有特征，不能进入后续数据集。
    case_ids = sorted(
        case_id for case_id in clinical_ids if case_id in all_feature_ids
    )
    cohort_id_set = set(case_ids)
    cohort_tables = [
        FeatureTableData(
            label_token=table.label_token,
            path=table.path,
            frame=table.frame.loc[table.frame["ID"].isin(cohort_id_set)].copy(),
            feature_columns=table.feature_columns,
        )
        for table in tables
    ]

    results: list[SplitResult] = []
    for offset in range(repeats):
        split_index = offset + 1
        current_seed = base_seed if cv_enabled else base_seed + offset
        assignment = _make_assignment(
            case_ids=case_ids,
            labels_by_id=labels_by_id,
            groups_by_id=groups_by_id,
            train_ratio=train_ratio,
            stratify=stratify,
            seed=current_seed,
            cv_enabled=cv_enabled,
            cv_folds=int(cv_folds or 0),
        )
        _validate_label_subsets(
            tables=cohort_tables,
            assignment=assignment,
            labels_by_id=labels_by_id,
            cv_enabled=cv_enabled,
            cv_folds=cv_folds,
        )

        modeling_tables: list[ModelingTable] = []
        if legacy_single:
            assignment_path = issues_dir / ASSIGNMENT_FILENAME
            assignment.to_csv(
                assignment_path, index=False, encoding="utf-8-sig", lineterminator="\n"
            )
            modeling_frames = _build_modeling_frames(
                tables=cohort_tables,
                assignment=assignment,
                labels_by_id=labels_by_id,
                label_column=label_column,
                cv_enabled=cv_enabled,
            )
            for table, frame in modeling_frames:
                modeling_path = issues_dir / f"modeling_data_label{table.label_token}.csv"
                frame.to_csv(
                    modeling_path, index=False, encoding="utf-8-sig", lineterminator="\n"
                )
                modeling_tables.append(ModelingTable(
                    label=table.label_token,
                    path=modeling_path,
                    rows=len(frame),
                    feature_count=len(table.feature_columns),
                ))
        else:
            if label_column in {"split", "fold"} or label_column == id_column:
                raise SplitError(
                    "E4001",
                    f"结局列 {label_column!r} 与划分保留列或 ID 列冲突，"
                    "请修改 data.label_column",
                )
            group_frame = assignment.copy()
            group_frame.insert(
                1, label_column, group_frame["ID"].map(labels_by_id).astype(int)
            )
            front = ["ID", label_column, "split"] + (["fold"] if cv_enabled else [])
            group_frame = group_frame[front]
            if id_column != "ID":
                group_frame = group_frame.rename(columns={"ID": id_column})
                front[0] = id_column
            source_order = {
                case_id: position
                for position, case_id in enumerate(
                    clinical[id_column].astype(str).tolist()
                )
            }
            group_frame["_source_order"] = group_frame[id_column].map(source_order)
            group_frame = (
                group_frame.sort_values("_source_order", kind="stable")
                .drop(columns="_source_order")
                .reset_index(drop=True)
            )
            assignment_path = output_dir / f"group_{split_index}.csv"
            group_frame.to_csv(
                assignment_path, index=False, encoding="utf-8-sig", lineterminator="\n"
            )

        train_count = int((assignment["split"] == "train").sum())
        valid_count = int((assignment["split"] == "valid").sum())
        results.append(SplitResult(
            assignment_path=assignment_path,
            issues_path=issues_dir / ISSUES_FILENAME,
            modeling_tables=tuple(modeling_tables),
            train_count=train_count,
            valid_count=valid_count,
            cv_enabled=cv_enabled,
            cv_folds=cv_folds,
            warnings=tuple(warnings),
            split_index=split_index,
            seed=current_seed,
        ))

    write_clinical_issues(issues_dir / ISSUES_FILENAME, issues)
    return results


def run_split(cfg: ProjectConfig, allow_failed_cases: bool = False) -> SplitResult:
    """执行划分并返回首轮结果；需要全部轮次时调用 run_split_batch。"""
    return run_split_batch(cfg, allow_failed_cases=allow_failed_cases)[0]
