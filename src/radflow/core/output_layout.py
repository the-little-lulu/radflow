# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""固定英文输出目录与 work_dir 边界检查；comparison 仅在比较时创建。"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from radflow.core.config import ProjectConfig
from radflow.core.errors import ConfigError

OUTPUT_DIRECTORIES = (
    "dicom",
    "features",
    "selection",
    "models",
    "metrics",
    "figures",
    "reports",
)

# compare only creates this section when actually run.
OPTIONAL_OUTPUT_DIRECTORIES = ("comparison",)
OUTPUT_SECTIONS = OUTPUT_DIRECTORIES + OPTIONAL_OUTPUT_DIRECTORIES


def output_path(cfg: ProjectConfig, section: str, *parts: str) -> Path:
    """返回固定输出区段内的路径，并拒绝越出 work_dir。"""
    if section not in OUTPUT_SECTIONS:
        raise ConfigError(
            [f"未知输出目录区段 {section}；仅允许 {', '.join(OUTPUT_SECTIONS)}"],
            code="E2002",
        )
    target = cfg.work_dir / section
    for part in parts:
        target = target / part
    return cfg.ensure_within_work_dir(target)


def prepare_output_dir(cfg: ProjectConfig, section: str, *parts: str) -> Path:
    """创建并返回固定输出区段内的目录。"""
    path = output_path(cfg, section, *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_output_layout(
    cfg: ProjectConfig,
    sections: Iterable[str] | None = None,
) -> dict[str, Path]:
    """创建工作目录及指定区段；sections=None 时创建全部七类常规目录。"""
    root = cfg.ensure_within_work_dir(cfg.work_dir)
    root.mkdir(parents=True, exist_ok=True)
    selected = OUTPUT_DIRECTORIES if sections is None else tuple(sections)
    return {
        section: prepare_output_dir(cfg, section)
        for section in selected
    }
