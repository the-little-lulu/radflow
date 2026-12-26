# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""项目预检（dry-run）：在耗时计算开始前，用秒级操作发现配置与数据问题。

设计边界：本模块只读文件、对名单、查几何，绝不执行特征提取等重计算。
所有检查收集为结构化结果，由 CLI 统一打印；任何致命错误都使退出码非零，
便于在脚本/自动化流程中拦截。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from radflow.core.config import ProjectConfig
from radflow.core.errors import RadflowError
from radflow.core.io import RoiTask, build_roi_tasks, discover_cases, validate_pair


@dataclass
class CheckReport:
    """预检结果容器。"""

    ok: list[str] = field(default_factory=list)       # 通过项
    warnings: list[str] = field(default_factory=list)  # 非致命提醒
    errors: list[str] = field(default_factory=list)    # 致命错误
    roi_tasks: list[RoiTask] = field(default_factory=list)  # 逐病例、逐 label 任务

    @property
    def passed(self) -> bool:
        """无致命错误即视为预检通过。"""
        return not self.errors

    def add_ok(self, msg: str) -> None:
        self.ok.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)


def run_preflight(cfg: ProjectConfig) -> CheckReport:
    """按配置执行全套预检，返回 :class:`CheckReport`。

    检查项：
        1. 四个关键路径存在（影像目录、mask 目录、参数文件、工作目录可创建）；
        2. 影像与 mask 能按后缀一一配对；
        3. 每对数据几何一致（尺寸、间距、方向）；
        4. 临床表若已声明，检查文件与关键列（M2 起启用建模时需要）。
    """
    report = CheckReport()
    report.add_warning(
        "请人工确认影像像素中未烧录姓名、检查日期等身份信息；"
        "程序无法自动识别像素文字（burned-in annotation）"
    )
    data_cfg = cfg.raw.get("data", {})
    extract_cfg = cfg.raw.get("extraction", {})
    project_cfg = cfg.raw.get("project", {})

    # 1. 路径存在性
    image_dir = cfg.resolve(data_cfg["image_dir"])
    mask_dir = cfg.resolve(data_cfg["mask_dir"])
    params_yaml = cfg.resolve(extract_cfg["pyradiomics_yaml"])

    for label, path, must_exist in (
        ("影像目录", image_dir, True),
        ("mask 目录", mask_dir, True),
        ("PyRadiomics 参数文件", params_yaml, True),
    ):
        if path.exists():
            report.add_ok(f"{label}存在: {path}")
        else:
            report.add_error(f"{label}不存在: {path}")

    work_dir = cfg.resolve(project_cfg["work_dir"])
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        report.add_ok(f"工作目录可写: {work_dir}")
    except OSError as exc:
        report.add_error(f"工作目录无法创建 {work_dir}: {exc}")

    # 只要前置路径有错，后续配对/几何检查没有意义
    if not report.passed:
        return report

    # 2. 配对检查
    try:
        pairs = discover_cases(
            image_dir=image_dir,
            mask_dir=mask_dir,
            image_suffix=data_cfg["image_suffix"],
            mask_suffix=data_cfg["mask_suffix"],
        )
        report.add_ok(f"配对成功，共 {len(pairs)} 个病例: "
                      f"{', '.join(p.case_id for p in pairs)}")
    except RadflowError as exc:
        report.add_error(f"数据配对失败: {exc}")
        return report

    # 3. 逐病例几何校验
    for pair in pairs:
        try:
            meta = validate_pair(pair)
            tasks = build_roi_tasks(pair)
            report.roi_tasks.extend(tasks)
            labels = [task.label for task in tasks]
            report.add_ok(
                f"病例 {pair.case_id} 几何一致，尺寸 {meta['size']}，"
                f"间距 {tuple(round(x, 3) for x in meta['spacing'])}"
            )
            if len(labels) > 1:
                report.add_warning(
                    f"病例 {pair.case_id} 含多个 label {labels}，将按 label 分开提取"
                )
            else:
                report.add_ok(f"病例 {pair.case_id} ROI label: {labels[0]}")
        except RadflowError as exc:
            report.add_error(f"病例 {pair.case_id} ROI/几何校验失败: {exc}")
        except Exception as exc:  # noqa: BLE001 第三方库异常兜底，不带错误码
            report.add_error(f"病例 {pair.case_id} 读取异常: {exc}")

    # 4. 临床表（可选；M1 提特征不强制，缺失只提醒不报错）
    clinic_rel = data_cfg.get("clinical_csv")
    if clinic_rel:
        clinic_path = cfg.resolve(clinic_rel)
        if clinic_path.exists():
            _check_clinical_columns(clinic_path, data_cfg, report)
        else:
            report.add_warning(
                f"临床表不存在: {clinic_path}（仅提取特征可忽略，建模前必须补齐）"
            )

    return report


def _check_clinical_columns(
    clinic_path: Path, data_cfg: dict, report: CheckReport
) -> None:
    """校验临床表的关键列是否齐全。"""
    import pandas as pd

    try:
        df = pd.read_csv(clinic_path)
    except Exception as exc:  # noqa: BLE001
        report.add_error(f"临床表读取失败 {clinic_path}: {exc}")
        return

    report.add_ok(f"临床表可读: {clinic_path.name}（{len(df)} 行）")
    for key, label in (
        ("id_column", "ID 列"),
        ("label_column", "结局标签列"),
    ):
        col = data_cfg.get(key)
        if col and col not in df.columns:
            report.add_error(
                f"[E4001] 临床表缺少{label}: '{col}'；split 前必须补齐"
            )
    group_col = data_cfg.get("group_column")
    if group_col and group_col not in df.columns:
        report.add_warning(
            f"临床表缺少病人分组列: '{group_col}'；split 将按一个病例 ID 即一个病人划分"
        )
