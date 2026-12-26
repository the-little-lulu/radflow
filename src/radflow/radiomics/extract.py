# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""影像组学特征提取：逐病例、逐 label 分表，单例失败可记录后继续。"""
from __future__ import annotations

import logging
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from radiomics import featureextractor

from radflow.core.errors import DataError, ExtractionError
from radflow.core.io import CasePair, RoiTask, build_roi_tasks, validate_pair
from radflow.radiomics.failures import (
    ExtractionFailure,
    FeatureValueIssue,
    inspect_feature_values,
    write_failures,
)
from radflow.radiomics.preprocessing import (
    PreprocessOutput,
    PreprocessSettings,
    parse_preprocess_settings,
    preprocess_case,
    prepare_preprocess_output,
)

logger = logging.getLogger(__name__)

DIAGNOSTIC_PREFIX = "diagnostics_"
Label = int | float
_WORKER_EXTRACTOR = None
_WORKER_PREPROCESSING: PreprocessSettings | None = None
_WORKER_PREPROCESS_OUTPUT: PreprocessOutput | None = None


@dataclass(frozen=True)
class FeatureTable:
    """一个 label 的成功特征表。"""

    label: Label
    path: Path
    rows: int
    feature_count: int


@dataclass(frozen=True)
class ExtractionBatchResult:
    """一次批量提取的全部表、失败记录与统一问题清单路径。"""

    tables: tuple[FeatureTable, ...]
    failures: tuple[ExtractionFailure, ...]
    failure_csv: Path
    value_issues: tuple[FeatureValueIssue, ...] = ()

    @property
    def missing_value_count(self) -> int:
        """缺失、非数值或非有限特征值的单元格总数。"""
        return len(self.value_issues)

    @property
    def incomplete_task_count(self) -> int:
        """存在无效特征值的病例-label 任务数。"""
        return len({(issue.case_id, issue.label) for issue in self.value_issues})

    @property
    def incomplete_case_count(self) -> int:
        """存在无效特征值的病例数（跨 label 去重）。"""
        return len({issue.case_id for issue in self.value_issues})

    @property
    def output_csv(self) -> Path | None:
        """兼容单 label 调用方：返回第一张表；全部失败时为 None。"""
        return self.tables[0].path if self.tables else None

    @property
    def failed_case_count(self) -> int:
        """按病例 ID 去重后的失败病例数。"""
        return len({failure.case_id for failure in self.failures})


def _read_params(params_yaml: Path) -> dict:
    """读取 PyRadiomics YAML；radflow 专用段由调用方分离。"""
    params_yaml = Path(params_yaml)
    if not params_yaml.exists():
        raise ExtractionError(
            "E3005",
            f"PyRadiomics 参数文件不存在: {params_yaml}，请检查 extraction.pyradiomics_yaml 配置",
        )
    with params_yaml.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)
    if not isinstance(params, dict):
        raise ExtractionError("E3005", f"PyRadiomics 参数文件根节点必须是映射: {params_yaml.name}")
    return params


def _preprocessing_from_params(params: dict) -> PreprocessSettings | None:
    """校验并读取 radflow.preprocessing；没有该段的模板保持原生行为。"""
    try:
        return parse_preprocess_settings(params.get("radflow"))
    except ValueError as exc:
        raise ExtractionError(
            "E3016", f"radflow.preprocessing 参数无效: {exc}"
        ) from exc


def build_extractor(params_yaml: Path) -> featureextractor.RadiomicsFeatureExtractor:
    """根据参数 YAML 构建 PyRadiomics 提取器。"""
    params_yaml = Path(params_yaml)
    params = _read_params(params_yaml)
    _preprocessing_from_params(params)  # 提前校验，避免工作进程处理病例时才暴露配置错误
    params.pop("radflow", None)
    extractor = featureextractor.RadiomicsFeatureExtractor(params)
    logger.info("提取器构建完成，参数文件: %s", params_yaml.name)
    return extractor


def load_preprocessing_settings(params_yaml: Path) -> PreprocessSettings | None:
    """读取模板中的 MR 内存预处理配置。"""
    return _preprocessing_from_params(_read_params(Path(params_yaml)))


def _label_token(label: Label) -> str:
    """把数值 label 转为文件名片段；整数浮点统一去掉 .0。"""
    if isinstance(label, float) and label.is_integer():
        return str(int(label))
    return str(label)


def _safe_reason(exc: Exception, pair: CasePair) -> str:
    """避免第三方异常把完整输入目录写入失败清单。"""
    message = str(exc).strip() or exc.__class__.__name__
    for path in (pair.image_path, pair.mask_path):
        message = message.replace(str(path), path.name)
        message = message.replace(str(path.parent), "<INPUT_DIR>")
    return message[:2000]


def _resolve_label(
    extractor: featureextractor.RadiomicsFeatureExtractor, label: Label | None
) -> Label:
    """确定本次执行的 label；未显式传入时使用提取器默认值。"""
    if label is not None:
        return label
    return (getattr(extractor, "settings", None) or {}).get("label", 1)


def _execute_extraction(
    extractor: featureextractor.RadiomicsFeatureExtractor,
    pair: CasePair,
    target_label: Label,
    image_source,
    mask_source,
) -> dict:
    """对文件路径或已预处理的 SimpleITK 影像执行提取。"""
    size = image_source.GetSize() if hasattr(image_source, "GetSize") else None
    logger.info("开始提取病例 %s，label %s，尺寸 %s", pair.case_id, target_label, size)
    try:
        raw = extractor.execute(image_source, mask_source, label=target_label)
    except Exception as exc:  # noqa: BLE001 第三方异常按类型归类后再抛出
        message = str(exc).lower()
        is_bounds = (
            ("roi" in message or "mask" in message)
            and any(marker in message for marker in ("bound", "outside image", "exceed"))
        )
        if is_bounds:
            raise DataError(
                "E1013",
                f"病例 {pair.case_id} 的 label {target_label} ROI 越界："
                "PyRadiomics 报告 ROI/包围盒超出影像范围，请核对勾画与影像空间位置；"
                "禁止通过改写 ROI 迁就影像",
            ) from exc
        raise

    row: dict = {"ID": pair.case_id}
    for key, value in raw.items():
        if key.startswith(DIAGNOSTIC_PREFIX):
            continue
        row[key] = getattr(value, "item", lambda: value)()
    return row


def extract_one(
    extractor: featureextractor.RadiomicsFeatureExtractor,
    pair: CasePair,
    label: Label | None = None,
    preprocessing: PreprocessSettings | None = None,
) -> dict:
    """提取一个病例在指定 label 上的特征，返回 ID + 非诊断特征。"""
    meta = validate_pair(pair)
    target_label = _resolve_label(extractor, label)
    if preprocessing is not None:
        image, mask = preprocess_case(pair, (target_label,), preprocessing)
        return _execute_extraction(extractor, pair, target_label, image, mask)

    logger.info("开始提取病例 %s，label %s，尺寸 %s", pair.case_id, target_label, meta["size"])
    return _execute_extraction(
        extractor,
        pair,
        target_label,
        str(pair.image_path),
        str(pair.mask_path),
    )


def _failure_outcome(pair: CasePair, label: Label, exc: Exception) -> dict:
    """把异常转换为可跨进程汇总的单任务结果。"""
    if isinstance(exc, DataError):
        return {
            "fatal": True,
            "case_id": pair.case_id,
            "label": label,
            "error_code": exc.code,
            "reason": str(exc),
        }
    code = getattr(exc, "code", None) or "E3011"
    return {
        "fatal": False,
        "case_id": pair.case_id,
        "label": label,
        "error_code": code,
        "reason": _safe_reason(exc, pair),
    }


def _success_outcome(pair: CasePair, label: Label, row: dict) -> dict:
    """构造成功结果。"""
    return {"case_id": pair.case_id, "label": label, "row": row}


def _run_task(
    extractor: featureextractor.RadiomicsFeatureExtractor,
    task: RoiTask,
    preprocessing: PreprocessSettings | None = None,
) -> dict:
    """执行一个任务并把异常转为可序列化结果。"""
    try:
        if preprocessing is None:
            row = extract_one(extractor, task.pair, label=task.label)
        else:
            row = extract_one(
                extractor, task.pair, label=task.label, preprocessing=preprocessing
            )
        return _success_outcome(task.pair, task.label, row)
    except Exception as exc:  # noqa: BLE001 已按 DataError/普通失败分类
        return _failure_outcome(task.pair, task.label, exc)


@dataclass(frozen=True)
class CaseWork:
    """同一病例的全部 label；预处理只执行一次。"""

    pair: CasePair
    labels: tuple[Label, ...]


def _run_case(
    extractor: featureextractor.RadiomicsFeatureExtractor,
    case: CaseWork,
    preprocessing: PreprocessSettings | None,
    preprocess_output: PreprocessOutput | None = None,
) -> list[dict]:
    """预处理一个病例后依次执行其全部 label；无预处理时保持逐任务读文件。"""
    if preprocessing is None:
        return [
            _run_task(extractor, RoiTask(pair=case.pair, label=label))
            for label in case.labels
        ]

    try:
        image, mask = preprocess_case(
            case.pair,
            case.labels,
            preprocessing,
            output=preprocess_output,
        )
    except Exception as exc:  # noqa: BLE001 预处理失败影响该病例的全部 label
        return [_failure_outcome(case.pair, label, exc) for label in case.labels]

    outcomes: list[dict] = []
    for label in case.labels:
        try:
            row = _execute_extraction(extractor, case.pair, label, image, mask)
            outcomes.append(_success_outcome(case.pair, label, row))
        except Exception as exc:  # noqa: BLE001 已按 DataError/普通失败分类
            outcomes.append(_failure_outcome(case.pair, label, exc))
    return outcomes


def _init_worker(
    params_yaml: str,
    random_seed: int,
    preprocess_output: PreprocessOutput | None = None,
    skip_preprocessing: bool = False,
) -> None:
    """进程池初始化：每个进程只构建一次提取器，并固定随机种子。"""
    global _WORKER_EXTRACTOR, _WORKER_PREPROCESSING, _WORKER_PREPROCESS_OUTPUT
    random.seed(random_seed)
    np.random.seed(random_seed % (2**32))
    path = Path(params_yaml)
    _WORKER_EXTRACTOR = build_extractor(path)
    _WORKER_PREPROCESSING = (
        None if skip_preprocessing else load_preprocessing_settings(path)
    )
    _WORKER_PREPROCESS_OUTPUT = preprocess_output


def _worker_run_task(task: RoiTask) -> dict:
    """进程池单任务入口，保留给兼容调用。"""
    if _WORKER_EXTRACTOR is None:
        raise RuntimeError("提取器尚未在工作进程中初始化")
    return _run_task(_WORKER_EXTRACTOR, task, _WORKER_PREPROCESSING)


def _worker_run_case(case: CaseWork) -> list[dict]:
    """进程池病例入口；同一病例的多 label 共享一次预处理。"""
    if _WORKER_EXTRACTOR is None:
        raise RuntimeError("提取器尚未在工作进程中初始化")
    return _run_case(
        _WORKER_EXTRACTOR,
        case,
        _WORKER_PREPROCESSING,
        _WORKER_PREPROCESS_OUTPUT,
    )


def _prepare_tasks(pairs: list[CasePair]) -> list[RoiTask]:
    """先完成几何和全部 label 枚举；任何空 ROI/几何错误在计算前中止。"""
    tasks: list[RoiTask] = []
    for pair in pairs:
        validate_pair(pair)
        tasks.extend(build_roi_tasks(pair))
    return sorted(tasks, key=lambda task: (task.case_id, float(task.label)))


def _prepare_case_work(pairs: list[CasePair]) -> tuple[list[RoiTask], list[CaseWork]]:
    """准备有序 label 任务，并按病例分组以复用预处理结果。"""
    tasks = _prepare_tasks(pairs)
    pairs_by_case: dict[str, CasePair] = {}
    labels_by_case: dict[str, list[Label]] = {}
    case_order: list[str] = []
    for task in tasks:
        if task.case_id not in labels_by_case:
            case_order.append(task.case_id)
            pairs_by_case[task.case_id] = task.pair
            labels_by_case[task.case_id] = []
        labels_by_case[task.case_id].append(task.label)
    cases = [
        CaseWork(pair=pairs_by_case[case_id], labels=tuple(labels_by_case[case_id]))
        for case_id in case_order
    ]
    return tasks, cases


def extract_batch(
    pairs: list[CasePair],
    params_yaml: Path,
    output_dir: Path,
    n_jobs: int = 1,
    random_seed: int = 42,
    preprocess_output: PreprocessOutput | None = None,
    skip_preprocessing: bool = False,
    feature_filename: str | None = None,
    failure_csv: Path | None = None,
) -> ExtractionBatchResult:
    """批量提取并按 label 写 CSV；output_dir 也兼容旧的 CSV 文件路径参数。"""
    if not pairs:
        raise ExtractionError("E3006", "病例列表为空，无法提取，请先完成数据配对检查")

    output_dir = Path(output_dir)
    if output_dir.suffix.lower() == ".csv":
        output_dir = output_dir.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks, cases = _prepare_case_work(pairs)
    if feature_filename is not None:
        feature_path = Path(feature_filename)
        if feature_path.name != feature_filename or feature_path.suffix.lower() != ".csv":
            raise ExtractionError(
                "E3007",
                "feature_filename 只能是 features 输出目录下的 .csv 文件名，不得包含目录",
            )
    requested_label_count = len({task.label for task in tasks})
    preprocessing = (
        None if skip_preprocessing else load_preprocessing_settings(params_yaml)
    )
    if preprocess_output is not None:
        if preprocessing is None:
            raise ExtractionError(
                "E3016", "跳过 MR 预处理时不能同时请求保存新的预处理结果"
            )
        prepare_preprocess_output([case.pair for case in cases], preprocess_output)
    outcomes: list[dict] = []
    if n_jobs > 1 and len(cases) > 1:
        workers = min(int(n_jobs), len(cases))
        logger.info("使用 %d 个进程并行处理 %d 个病例、%d 个 label 任务", workers, len(cases), len(tasks))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(
                str(params_yaml),
                int(random_seed),
                preprocess_output,
                skip_preprocessing,
            ),
        ) as pool:
            case_outcomes = list(pool.map(_worker_run_case, cases, chunksize=1))
        outcomes = [outcome for case_result in case_outcomes for outcome in case_result]
    else:
        random.seed(random_seed)
        np.random.seed(int(random_seed) % (2**32))
        extractor = build_extractor(params_yaml)
        for case in cases:
            outcomes.extend(
                _run_case(extractor, case, preprocessing, preprocess_output)
            )

    if len(outcomes) != len(tasks):
        raise ExtractionError(
            "E3007", f"病例任务结果数量不一致：应有 {len(tasks)} 个，实际 {len(outcomes)} 个"
        )

    rows_by_label: dict[Label, list[dict]] = {}
    reference_cols: dict[Label, list[str]] = {}
    failures: list[ExtractionFailure] = []
    value_issues: list[FeatureValueIssue] = []

    for task, outcome in zip(tasks, outcomes):
        if outcome.get("fatal"):
            raise DataError(outcome["error_code"], outcome["reason"])
        if outcome.get("error_code"):
            failures.append(ExtractionFailure(
                case_id=task.case_id,
                label=task.label,
                error_code=outcome["error_code"],
                reason=outcome["reason"],
            ))
            logger.error(
                "病例 %s label %s 提取失败 [%s]：%s",
                task.case_id, task.label, outcome["error_code"], outcome["reason"],
            )
            continue

        row = outcome["row"]
        cols = [c for c in row if c != "ID"]
        label = task.label
        if label not in reference_cols:
            reference_cols[label] = cols
        elif cols != reference_cols[label]:
            raise ExtractionError(
                "E3007",
                f"病例 {task.case_id} label {label} 的特征列与同 label 首个病例不一致，"
                "无法拼接成统一特征矩阵；请检查各病例影像与参数模板是否一致",
            )
        rows_by_label.setdefault(label, []).append(row)

    tables: list[FeatureTable] = []
    for label in sorted(rows_by_label, key=float):
        rows = rows_by_label[label]
        cols = reference_cols[label]
        df = pd.DataFrame(rows, columns=["ID", *cols])
        label_value_issues = inspect_feature_values(df, label)
        if label_value_issues:
            value_issues.extend(label_value_issues)
            by_case: dict[str, list[FeatureValueIssue]] = {}
            for issue in label_value_issues:
                by_case.setdefault(issue.case_id, []).append(issue)
            for case_id in sorted(by_case):
                case_issues = by_case[case_id]
                kind_counts = Counter(issue.issue_type for issue in case_issues)
                preview = ", ".join(
                    f"{issue.feature_name}:{issue.issue_type}"
                    for issue in case_issues[:8]
                )
                if len(case_issues) > 8:
                    preview += f" ...（其余 {len(case_issues) - 8} 项见清单）"
                reason = (
                    f"特征完整性校验发现 {len(case_issues)} 个缺失或无效值"
                    f"（missing={kind_counts['missing']}, "
                    f"non_numeric={kind_counts['non_numeric']}, "
                    f"non_finite={kind_counts['non_finite']}）：{preview}。"
                    "完整明细见 extraction_failures.csv；未做缺失值填充"
                )
                failures.append(ExtractionFailure(
                    case_id=case_id,
                    label=label,
                    error_code="E3017",
                    reason=reason,
                ))
                logger.error(
                    "病例 %s label %s 特征完整性校验未通过：%d 个无效值",
                    case_id, label, len(case_issues),
                )
            incomplete_ids = set(by_case)
            df = df.loc[
                ~df["ID"].astype(str).isin(incomplete_ids)
            ].reset_index(drop=True)
        if feature_filename and requested_label_count > 1:
            custom_name = Path(feature_filename)
            filename = (
                f"{custom_name.stem}_label{_label_token(label)}"
                f"{custom_name.suffix}"
            )
        else:
            filename = feature_filename or f"features_label{_label_token(label)}.csv"
        path = output_dir / filename
        df.to_csv(path, index=False, encoding="utf-8-sig")
        table = FeatureTable(
            label=label,
            path=path,
            rows=len(df),
            feature_count=len(cols),
        )
        tables.append(table)
        logger.info(
            "label %s 特征表已写出: %s（%d 个病例，%d 个特征）",
            label, path, len(df), len(cols),
        )

    sorted_value_issues = tuple(sorted(
        value_issues,
        key=lambda issue: (float(issue.label), issue.case_id, issue.feature_name),
    ))
    failure_csv = Path(failure_csv) if failure_csv is not None else output_dir / "extraction_failures.csv"
    write_failures(failures, failure_csv, sorted_value_issues)
    if failures:
        logger.warning(
            "本次提取有 %d 个失败任务，失败清单: %s", len(failures), failure_csv
        )
    return ExtractionBatchResult(
        tables=tuple(tables),
        failures=tuple(failures),
        failure_csv=failure_csv,
        value_issues=sorted_value_issues,
    )
