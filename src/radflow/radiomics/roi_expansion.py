# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""在每个二维切片的 i/j 平面生成肿瘤外围环状 ROI。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation

from radflow.core.config import ConfigError, ProjectConfig
from radflow.core.errors import DataError
from radflow.core.io import CasePair, discover_cases, validate_pair

_GEOMETRY_ATOL = 1e-6


@dataclass(frozen=True)
class ExpansionSettings:
    """ROI 扩张参数；半径单位为体素，不是毫米。"""

    source_label: int
    ring_label: int
    radius_pixels: int
    output_dir: Path


@dataclass(frozen=True)
class ExpansionFailure:
    """单例扩张失败，不中断其余病例。"""

    case_id: str
    code: str
    reason: str


@dataclass(frozen=True)
class ExpansionBatchResult:
    """全部配对病例的扩张结果。"""

    output_dir: Path
    source_label: int
    ring_label: int
    radius_pixels: int
    succeeded: tuple[str, ...]
    ring_voxels: dict[str, int]
    failures: tuple[ExpansionFailure, ...]


def _positive_label(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(
            [f"[roi_expansion] {name} 必须是 >=1 的整数"], code="E2005"
        )
    return value


def parse_settings(cfg: ProjectConfig) -> ExpansionSettings:
    """读取并校验可选的 roi_expansion 配置段。"""
    block = cfg.raw.get("roi_expansion")
    if not isinstance(block, dict):
        raise ConfigError(
            ["执行 expand 时必须提供 [roi_expansion] 配置段"], code="E2001"
        )
    source_label = _positive_label(block.get("source_label"), "source_label")
    ring_label = _positive_label(block.get("ring_label"), "ring_label")
    if source_label == ring_label:
        raise ConfigError(
            ["[roi_expansion] source_label 与 ring_label 必须不同"], code="E2002"
        )
    radius = block.get("radius_pixels")
    if not isinstance(radius, int) or isinstance(radius, bool) or radius < 1:
        raise ConfigError(
            ["[roi_expansion] radius_pixels 必须是 >=1 的整数，单位为体素"],
            code="E2005",
        )
    output_dir = block.get("output_dir")
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ConfigError(
            ["[roi_expansion] output_dir 必须是非空字符串路径"], code="E2001"
        )
    return ExpansionSettings(
        source_label=source_label,
        ring_label=ring_label,
        radius_pixels=radius,
        output_dir=cfg.resolve(output_dir),
    )


def _ensure_separate_output_dir(output_dir: Path, input_dirs: tuple[Path, ...]) -> None:
    """输出目录与任一当前输入目录存在包含关系时拒绝执行。"""
    output_dir = output_dir.resolve()
    for input_dir in input_dirs:
        input_dir = input_dir.resolve()
        overlaps = (
            output_dir == input_dir
            or output_dir.is_relative_to(input_dir)
            or input_dir.is_relative_to(output_dir)
        )
        if overlaps:
            raise ConfigError(
                [
                    f"roi_expansion.output_dir={output_dir} 与输入目录 {input_dir} "
                    "相同或互相包含；请使用独立的平级目录，禁止覆盖原始 mask"
                ],
                code="E2002",
            )


def expand_mask_array(
    mask_array: np.ndarray,
    *,
    source_label: int,
    ring_label: int,
    radius_pixels: int,
) -> tuple[np.ndarray, int]:
    """返回保留原肿瘤和新增瘤周环的 mask 数组及环体素数。

    二维数组在 y/x 平面膨胀；三维数组仅在每个 z 切片的 y/x 平面膨胀，
    结构元素在 z 方向厚度为 1，因此不会沿头脚方向扩展。
    """
    values = np.asarray(mask_array)
    if values.ndim not in (2, 3):
        raise DataError(
            "E1015", f"仅支持 2D 或 3D mask，实际数组维数为 {values.ndim}"
        )
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.bool_
    ):
        raise DataError("E1015", f"mask 像素类型 {values.dtype} 不是数值类型")

    if not np.any(values == source_label):
        raise DataError(
            "E1012",
            f"mask 中不存在 source_label={source_label}；"
            "请核对 roi_expansion.source_label 与当前 ROI",
        )
    if np.any(values == ring_label):
        raise DataError(
            "E1015",
            f"mask 已存在 ring_label={ring_label}；为避免覆盖既有 ROI，"
            "请改用未占用的 ring_label，或使用不含该 label 的输入 mask",
        )

    if np.issubdtype(values.dtype, np.integer):
        info = np.iinfo(values.dtype)
        if ring_label > info.max or ring_label < info.min:
            raise DataError(
                "E1015",
                f"ring_label={ring_label} 超出 mask 像素类型 {values.dtype} "
                f"的范围 [{info.min}, {info.max}]",
            )

    if values.ndim == 2:
        structure = np.ones(
            (2 * radius_pixels + 1, 2 * radius_pixels + 1), dtype=bool
        )
    else:
        structure = np.ones(
            (1, 2 * radius_pixels + 1, 2 * radius_pixels + 1), dtype=bool
        )

    source = values == source_label
    dilated = binary_dilation(source, structure=structure, border_value=0)
    ring_region = dilated & ~source
    occupied = ring_region & (values != 0)
    if np.any(occupied):
        overlapping = np.unique(values[occupied])
        labels = ", ".join(str(item.item()) for item in overlapping)
        raise DataError(
            "E1015",
            f"向外膨胀 {radius_pixels} 个体素后会覆盖其他非零 label：{labels}；"
            "请检查 ROI 间距、减小半径或先明确处理这些 label",
        )

    expanded = values.copy()
    expanded[ring_region] = ring_label
    return expanded, int(np.count_nonzero(ring_region))


def _verify_saved_mask(
    saved: sitk.Image,
    expected: sitk.Image,
    expected_array: np.ndarray,
    case_id: str,
) -> None:
    """重读临时 NIfTI，核对尺寸、几何与全部体素值。"""
    if saved.GetSize() != expected.GetSize():
        raise DataError("E1015", f"病例 {case_id} 写出后尺寸复核失败")
    comparisons = (
        ("origin", saved.GetOrigin(), expected.GetOrigin()),
        ("spacing", saved.GetSpacing(), expected.GetSpacing()),
        ("direction", saved.GetDirection(), expected.GetDirection()),
    )
    for name, actual, reference in comparisons:
        if not np.allclose(actual, reference, rtol=0.0, atol=_GEOMETRY_ATOL):
            raise DataError("E1015", f"病例 {case_id} 写出后 {name} 复核失败")
    saved_array = sitk.GetArrayFromImage(saved)
    if not np.array_equal(saved_array, expected_array):
        raise DataError("E1015", f"病例 {case_id} 写出后 mask 体素值复核失败")


def expand_mask_file(
    pair: CasePair,
    target: Path,
    settings: ExpansionSettings,
) -> int:
    """扩张单例 mask，原子写入目标路径并返回新增环体素数。"""
    mask = sitk.ReadImage(str(pair.mask_path))
    values = sitk.GetArrayFromImage(mask)
    expanded, ring_voxels = expand_mask_array(
        values,
        source_label=settings.source_label,
        ring_label=settings.ring_label,
        radius_pixels=settings.radius_pixels,
    )

    output_image = sitk.GetImageFromArray(expanded)
    output_image.CopyInformation(mask)
    lower_name = target.name.lower()
    suffix = ".nii.gz" if lower_name.endswith(".nii.gz") else ".nii"
    temporary = target.with_name(f".{target.stem}.tmp{suffix}")
    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        sitk.WriteImage(output_image, str(temporary), useCompression=suffix == ".nii.gz")
        saved = sitk.ReadImage(str(temporary))
        _verify_saved_mask(saved, mask, expanded, pair.case_id)
        temporary.replace(target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return ring_voxels


def run_roi_expansion(cfg: ProjectConfig) -> ExpansionBatchResult:
    """按当前 image_dir/mask_dir 配对病例，逐例生成独立的派生 mask。"""
    settings = parse_settings(cfg)
    data = cfg.raw["data"]
    image_dir = cfg.resolve(data["image_dir"])
    mask_dir = cfg.resolve(data["mask_dir"])
    _ensure_separate_output_dir(settings.output_dir, (image_dir, mask_dir))

    cases = discover_cases(
        image_dir,
        mask_dir,
        data["image_suffix"],
        data["mask_suffix"],
    )
    try:
        settings.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DataError(
            "E1015",
            f"无法创建 ROI 扩张输出目录 {settings.output_dir}："
            f"{exc.__class__.__name__}，请检查路径权限和磁盘空间",
        ) from exc

    succeeded: list[str] = []
    ring_voxels: dict[str, int] = {}
    failures: list[ExpansionFailure] = []
    for pair in cases:
        try:
            validate_pair(pair)
            target = settings.output_dir / f"{pair.case_id}{data['mask_suffix']}"
            count = expand_mask_file(pair, target, settings)
        except DataError as exc:
            failures.append(
                ExpansionFailure(pair.case_id, exc.code, exc.message)
            )
            continue
        except Exception as exc:  # 单例读取、写入或计算失败不得中断其他病例
            failures.append(
                ExpansionFailure(
                    pair.case_id,
                    "E1015",
                    f"{exc.__class__.__name__}: {exc}；请检查 mask、输出目录权限和磁盘空间",
                )
            )
            continue
        succeeded.append(pair.case_id)
        ring_voxels[pair.case_id] = count

    return ExpansionBatchResult(
        output_dir=settings.output_dir,
        source_label=settings.source_label,
        ring_label=settings.ring_label,
        radius_pixels=settings.radius_pixels,
        succeeded=tuple(succeeded),
        ring_voxels=ring_voxels,
        failures=tuple(failures),
    )
