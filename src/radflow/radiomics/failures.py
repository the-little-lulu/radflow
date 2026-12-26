# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""特征提取、特征值校验的统一问题清单与下游放行闸门。"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from radflow.core.errors import ExtractionError

EXTRACTION_FAILURES_FILENAME = "extraction_failures.csv"
_FAILURE_COLUMNS = (
    "case_id",
    "label",
    "error_code",
    "reason",
    "feature_name",
    "issue_type",
)
_VALUE_FAILURE_REASON = (
    "特征值缺失、非数值或非有限；该病例-label 已移出成功特征表，未做填充"
)


@dataclass(frozen=True)
class ExtractionFailure:
    """一个病例在一个 label 上的提取失败。"""

    case_id: str
    label: int | float
    error_code: str
    reason: str


@dataclass(frozen=True)
class FeatureValueIssue:
    """一个病例在一个 label 上的单个无效特征值。"""

    case_id: str
    label: int | float
    feature_name: str
    issue_type: str


def inspect_feature_values(
    frame: pd.DataFrame, label: int | float
) -> list[FeatureValueIssue]:
    """逐单元格检查特征，识别缺失、非数值和非有限数值，不做填充。"""
    issues: list[FeatureValueIssue] = []
    for feature_name in frame.columns:
        if feature_name == "ID":
            continue
        series = frame[feature_name]
        missing_mask = series.isna()
        if pd.api.types.is_string_dtype(series.dtype):
            stripped = series.astype("string").str.strip()
            missing_mask = missing_mask | stripped.eq("").fillna(False)
        numeric = pd.to_numeric(series, errors="coerce")
        non_numeric_mask = numeric.isna() & ~missing_mask
        finite_mask = numeric.map(
            lambda value: pd.notna(value) and math.isfinite(float(value))
        )
        non_finite_mask = numeric.notna() & ~finite_mask
        bad_mask = (
            missing_mask | non_numeric_mask | non_finite_mask
        ).fillna(False)
        for index in frame.index[bad_mask]:
            if bool(missing_mask.loc[index]):
                issue_type = "missing"
            elif bool(non_numeric_mask.loc[index]):
                issue_type = "non_numeric"
            else:
                issue_type = "non_finite"
            issues.append(FeatureValueIssue(
                case_id=str(frame.at[index, "ID"]),
                label=label,
                feature_name=str(feature_name),
                issue_type=issue_type,
            ))
    return issues


def failures_path(work_dir: Path) -> Path:
    """返回统一工作目录下的提取失败清单路径。"""
    return Path(work_dir) / "features" / EXTRACTION_FAILURES_FILENAME


def _task_key(case_id: object, label: object) -> tuple[str, str]:
    """把同一病例-label 的 1 与 1.0 归一化为同一个下游任务键。"""
    case = str(case_id or "")
    label_text = str(label or "")
    try:
        number = float(label_text)
        label_text = str(int(number)) if number.is_integer() else str(number)
    except (TypeError, ValueError):
        pass
    return case, label_text


def write_failures(
    failures: Iterable[ExtractionFailure],
    output_csv: Path,
    value_issues: Iterable[FeatureValueIssue] = (),
) -> Path:
    """覆盖写出统一问题清单；零问题也保留六列表头。

    提取失败每个病例-label 写一行，feature_name/issue_type 留空；特征值
    问题每个无效单元格写一行，并填写 feature_name/issue_type。同一任务的
    E3017 汇总行不再重复写出，下游按病例-label 去重计数。
    """
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    issues = list(value_issues)
    validation_keys = {
        _task_key(issue.case_id, issue.label) for issue in issues
    }
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_FAILURE_COLUMNS)
        for failure in failures:
            if (
                failure.error_code == "E3017"
                and _task_key(failure.case_id, failure.label) in validation_keys
            ):
                continue
            writer.writerow((
                failure.case_id,
                failure.label,
                failure.error_code,
                failure.reason,
                "",
                "",
            ))
        for issue in issues:
            writer.writerow((
                issue.case_id,
                issue.label,
                "E3017",
                _VALUE_FAILURE_REASON,
                issue.feature_name,
                issue.issue_type,
            ))
    return output_csv


def read_failures(work_dir: Path) -> list[dict[str, str]]:
    """读取统一问题清单，并按病例-label 去重为下游失败任务。

    新表中一个无效特征值占一行；旧版四列表仍可直接读取。文件不存在视为
    尚无提取记录。
    """
    path = failures_path(work_dir)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    tasks: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = _task_key(row.get("case_id", ""), row.get("label", ""))
        if key not in tasks:
            normalized = dict(row)
            normalized["case_id"], normalized["label"] = key
            tasks[key] = normalized
    return list(tasks.values())


def ensure_downstream_allowed(work_dir: Path, allow_failed_cases: bool = False) -> list[dict[str, str]]:
    """存在失败记录时阻止下游；只有显式开关可放行。"""
    rows = read_failures(work_dir)
    if not rows or allow_failed_cases:
        return rows

    details = []
    for row in rows[:5]:
        details.append(f"{row.get('case_id')} label {row.get('label')}")
    remaining = len(rows) - len(details)
    suffix = f"；另有 {remaining} 条" if remaining > 0 else ""
    raise ExtractionError(
        "E3012",
        f"当前工作目录有 {len(rows)} 个提取失败或特征值异常的病例-label 任务（{', '.join(details)}{suffix}）。"
        "下游划分、筛选、建模与一键运行默认拒绝启动；请先查看 "
        "features/extraction_failures.csv（每个无效特征值一行），"
        "或在确认风险后使用 --allow-failed-cases",
    )
