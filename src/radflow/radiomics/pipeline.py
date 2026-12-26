# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""提取流程编排：配对 -> 逐 label 提取。"""
from __future__ import annotations

import logging
from pathlib import Path


from radflow.core.config import ProjectConfig
from radflow.core.output_layout import prepare_output_dir
from radflow.core.io import discover_cases
from radflow.radiomics.failures import EXTRACTION_FAILURES_FILENAME
from radflow.radiomics.extract import (
    ExtractionBatchResult,
    extract_batch,
    load_preprocessing_settings,
)
from radflow.radiomics.preprocessing import PreprocessOutput

logger = logging.getLogger(__name__)

READER_OUTPUT_LAYOUT = {
    "Read A": ("Read A", "feature.csv"),
    "Read B": ("Read B", "feature.csv"),
}


def reader_output_defaults(
    mask_dir: Path,
    feature_subdir: str | None = None,
    feature_filename: str | None = None,
) -> tuple[str | None, str | None]:
    """按医生目录名补齐输出子目录和文件名；显式参数优先。"""
    defaults = READER_OUTPUT_LAYOUT.get(mask_dir.name)
    if defaults is None:
        return feature_subdir, feature_filename
    default_subdir, default_filename = defaults
    if feature_subdir is None:
        feature_subdir = default_subdir
    if feature_filename is None:
        feature_filename = default_filename
    return feature_subdir, feature_filename


def run_extraction(
    cfg: ProjectConfig,
    mask_dir: str | Path | None = None,
    feature_filename: str | None = None,
    feature_subdir: str | None = None,
) -> ExtractionBatchResult:
    """执行逐 label 特征提取；可临时覆盖 mask 目录和输出位置。"""
    data_cfg = cfg.raw["data"]
    extract_cfg = cfg.raw["extraction"]
    project_cfg = cfg.raw["project"]

    image_dir = cfg.resolve(data_cfg["image_dir"])
    mask_path = cfg.resolve(str(mask_dir if mask_dir is not None else data_cfg["mask_dir"]))
    feature_subdir, feature_filename = reader_output_defaults(
        mask_path, feature_subdir, feature_filename
    )
    params_yaml = cfg.resolve(extract_cfg["pyradiomics_yaml"])
    feature_dir = prepare_output_dir(cfg, "features", feature_subdir) if feature_subdir else prepare_output_dir(cfg, "features")

    pairs = discover_cases(
        image_dir=image_dir,
        mask_dir=mask_path,
        image_suffix=data_cfg["image_suffix"],
        mask_suffix=data_cfg["mask_suffix"],
    )
    logger.info("发现 %d 个配对病例", len(pairs))

    random_seed = int(project_cfg.get("random_seed", 42))
    configured_preprocessing = load_preprocessing_settings(params_yaml)
    input_is_preprocessed = bool(data_cfg.get("input_is_preprocessed", False))
    preprocessing = None if input_is_preprocessed else configured_preprocessing

    preprocess_output = None
    if preprocessing is not None and data_cfg.get("preprocess_dir"):
        preprocess_root = cfg.resolve(data_cfg["preprocess_dir"])
        preprocess_output = PreprocessOutput(
            image_dir=preprocess_root / "image",
            mask_dir=preprocess_root / "mask",
        )

    result = extract_batch(
        pairs,
        params_yaml,
        feature_dir,
        n_jobs=int(extract_cfg.get("n_jobs", 1)),
        random_seed=random_seed,
        preprocess_output=preprocess_output,
        skip_preprocessing=input_is_preprocessed,
        feature_filename=feature_filename,
        failure_csv=prepare_output_dir(cfg, "features") / EXTRACTION_FAILURES_FILENAME,
    )
    return result