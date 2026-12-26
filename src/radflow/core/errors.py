# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""统一错误码异常体系。

设计约定：
    - 所有面向用户的异常携带稳定错误码，与 docs/errors.md 对照表一一对应；
    - 消息为中文且带可操作的排查提示；
    - 终端只显示中文摘要（不含完整堆栈），不向磁盘写运行日志；
    - 错误码分段：E1xxx 数据/配对/几何、E2xxx 配置、E3xxx DICOM/提取、
      E4xxx 临床表/划分、E5xxx 筛选、E6xxx 建模、E7xxx 模型复用、E8xxx 输出/报告。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RadflowError(Exception):
    """全部 radflow 业务异常的基类。"""

    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class ConfigError(RadflowError):
    """配置错误（E2xxx）：缺字段、非法值、越界路径、不支持的开关。"""

    def __init__(self, problems: list[str], code: str = "E2001") -> None:
        self.problems = problems
        joined = "；".join(problems)
        super().__init__(code=code, message=f"配置校验发现 {len(problems)} 个问题：{joined}")


class DataError(RadflowError):
    """数据发现、配对与几何对齐错误（E1xxx）。"""


class ExtractionError(RadflowError):
    """DICOM 转换与特征提取错误（E3xxx）。"""


class SplitError(RadflowError):
    """临床表关联与数据划分错误（E4xxx）。"""


class SelectionError(RadflowError):
    """特征筛选链错误（E5xxx）。"""


class ModelingError(RadflowError):
    """建模、指标与图形错误（E6xxx）。"""


class ModelReuseError(RadflowError):
    """模型保存与复用预测错误（E7xxx）。"""


class OutputError(RadflowError):
    """结果目录与报告错误（E8xxx）。"""