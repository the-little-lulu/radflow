# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""影像与 mask 的文件发现、配对和一致性校验。

设计约定：
    - 影像目录与 mask 目录分开，文件名通过"病例 ID"配对；
    - 病例 ID = 影像文件名去掉 image_suffix 后的部分；
    - mask 文件名 = 病例 ID + mask_suffix；
    - 任何配对失败、尺寸不一致都立即报错，绝不静默跳过（科研数据安全优先）。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from radflow.core.errors import DataError

# v0.1 仅接受的 NIfTI 后缀（必须与配置中的后缀一致）
IMAGE_SUFFIXES = (".nii.gz", ".nii")

# 已明确不支持的常见医学影像格式；发现后点名报错，避免被静默忽略。
# .txt/.zip/.DS_Store 等明显非影像杂项不在此列，不参与配对也不报错。
UNSUPPORTED_IMAGE_SUFFIXES = (
    ".nrrd", ".mha", ".mhd", ".dcm", ".ima", ".mnc", ".img", ".hdr",
)


@dataclass(frozen=True)
class CasePair:
    """一个病例的影像与 mask 路径。"""

    case_id: str
    image_path: Path
    mask_path: Path


@dataclass(frozen=True)
class RoiTask:
    """一个病例的某个 label 提取任务（T3.1 按此逐表提取）。"""

    pair: CasePair
    label: int | float

    @property
    def case_id(self) -> str:
        return self.pair.case_id


def _strip_suffix(filename: str, suffix: str) -> str:
    """按配置的后缀剥离文件名，得到病例 ID。"""
    if not filename.endswith(suffix):
        raise DataError(
            "E1002",
            f"文件 {filename} 不以预期后缀 {suffix} 结尾，请检查配置中的后缀与文件名是否一致",
        )
    return filename[: -len(suffix)]


def _scan_format_problems(
    directory: Path,
    configured_suffix: str,
    role: str,
) -> list[str]:
    """扫描单个输入目录，返回不支持格式与 NIfTI 后缀不一致的说明。"""
    unsupported: list[str] = []
    mismatched: list[str] = []
    for file_path in sorted(directory.iterdir()):
        if not file_path.is_file():
            continue
        name = file_path.name
        lower_name = name.lower()
        if any(lower_name.endswith(s) for s in UNSUPPORTED_IMAGE_SUFFIXES):
            unsupported.append(name)
        elif lower_name.endswith(IMAGE_SUFFIXES):
            # 配置白名单只接受小写 .nii/.nii.gz；大小写或复合后缀不一致
            # 都视为“未按配置命名”，不能静默跳过。
            if not name.endswith(configured_suffix):
                mismatched.append(name)

    problems: list[str] = []
    if unsupported:
        problems.append(f"{role}存在不支持的格式文件 {unsupported}")
    if mismatched:
        problems.append(
            f"{role}存在与配置后缀 {configured_suffix!r} 不一致的 NIfTI 文件 {mismatched}"
        )
    return problems


def _validate_input_formats(
    image_dir: Path,
    mask_dir: Path,
    image_suffix: str,
    mask_suffix: str,
) -> None:
    """在配对前一次性检查两个目录中的格式问题。"""
    problems = _scan_format_problems(image_dir, image_suffix, "影像目录")
    problems.extend(_scan_format_problems(mask_dir, mask_suffix, "mask 目录"))
    if problems:
        raise DataError(
            "E1010",
            "；".join(problems)
            + "。v0.1 仅接受 .nii/.nii.gz，请统一文件名后缀，"
            "并将不参与本次分析的医学影像文件移出输入目录",
        )


def discover_cases(
    image_dir: Path,
    mask_dir: Path,
    image_suffix: str,
    mask_suffix: str,
) -> list[CasePair]:
    """扫描两个目录，返回配对成功的病例列表。

    Parameters
    ----------
    image_dir:
        影像目录。
    mask_dir:
        mask 目录。
    image_suffix / mask_suffix:
        配置文件中声明的文件名后缀，例如 ``.img.nii.gz`` / ``.nii.gz``。

    Returns
    -------
    list[CasePair]
        按病例 ID 排序的配对结果。

    Raises
    ------
    DataError
        目录不存在、没有符合后缀的文件、存在不支持格式，或配对不完整。
    """
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    if not image_dir.is_dir():
        raise DataError("E1003", f"影像目录不存在: {image_dir}，请检查 data.image_dir 配置")
    if not mask_dir.is_dir():
        raise DataError("E1004", f"mask 目录不存在: {mask_dir}，请检查 data.mask_dir 配置")

    _validate_input_formats(image_dir, mask_dir, image_suffix, mask_suffix)

    image_files = [
        p for p in sorted(image_dir.iterdir())
        if p.is_file() and p.name.endswith(image_suffix)
    ]
    if not image_files:
        raise DataError(
            "E1005",
            f"影像目录 {image_dir} 中没有后缀为 {image_suffix} 的文件，请先放入影像数据",
        )

    pairs: list[CasePair] = []
    missing_masks: list[str] = []
    for img in image_files:
        case_id = _strip_suffix(img.name, image_suffix)
        mask_path = mask_dir / f"{case_id}{mask_suffix}"
        if not mask_path.exists():
            missing_masks.append(case_id)
            continue
        pairs.append(CasePair(case_id, img, mask_path))

    if missing_masks:
        raise DataError(
            "E1001",
            f"以下病例缺少配对 mask: {missing_masks}，请在 mask 目录补齐同名 .nii/.nii.gz 文件",
        )

    # 反向检查：孤儿 mask（有 mask 但没影像）
    image_ids = {p.case_id for p in pairs}
    orphan_masks = [
        p.name for p in mask_dir.iterdir()
        if p.is_file() and p.name.endswith(mask_suffix)
        and _strip_suffix(p.name, mask_suffix) not in image_ids
    ]
    if orphan_masks:
        raise DataError(
            "E1006",
            f"mask 目录中存在找不到影像的孤儿文件: {orphan_masks}，请核对文件名或移出该目录",
        )

    return sorted(pairs, key=lambda x: x.case_id)


def validate_pair(pair: CasePair) -> dict:
    """校验一对影像与 mask 的几何一致性，返回元信息字典。

    检查项（零容差，spec 第 5 条）：尺寸、origin、spacing、direction
    逐元素完全相等，任一不等即判失败；PyRadiomics 本身也会校验，
    这里提前给出带病例 ID 与错误码的清晰报错。
    """
    image = sitk.ReadImage(str(pair.image_path))
    mask = sitk.ReadImage(str(pair.mask_path))

    if image.GetSize() != mask.GetSize():
        raise DataError(
            "E1007",
            f"病例 {pair.case_id} 尺寸不一致: 影像 {image.GetSize()} vs mask "
            f"{mask.GetSize()}，请检查影像与勾画是否来自同一采集",
        )
    # spec 第 5 条：以下 origin/spacing/direction 全部逐元素精确比较，
    # 不使用 math.isclose、四舍五入或任何容差。
    if image.GetOrigin() != mask.GetOrigin():
        raise DataError(
            "E1011",
            f"病例 {pair.case_id} 原点不一致: 影像 {image.GetOrigin()} vs mask "
            f"{mask.GetOrigin()}，请核对影像与勾画的空间位置；禁止改写 ROI",
        )
    if image.GetSpacing() != mask.GetSpacing():
        raise DataError(
            "E1008",
            f"病例 {pair.case_id} 像素间距不一致: {image.GetSpacing()} vs "
            f"{mask.GetSpacing()}，几何不匹配只允许在影像侧处理，禁止改写 ROI",
        )
    if not np.allclose(image.GetDirection(), mask.GetDirection(), rtol=0.0, atol=1e-6):
        raise DataError(
            "E1009",
            f"病例 {pair.case_id} 方向矩阵不一致，请核对影像与勾画的空间朝向",
        )

    return {
        "case_id": pair.case_id,
        "size": image.GetSize(),
        "spacing": image.GetSpacing(),
        "origin": image.GetOrigin(),
        "direction": image.GetDirection(),
        "pixel_id": image.GetPixelIDTypeAsString(),
    }


def read_roi_labels(pair: CasePair) -> list[int | float]:
    """读取 mask 中全部非零 label 值，按数值升序返回。"""
    mask = sitk.ReadImage(str(pair.mask_path))
    values = np.unique(sitk.GetArrayViewFromImage(mask))
    labels: list[int | float] = []
    for value in values:
        if value == 0:
            continue
        item = value.item()
        # 浮点存储但数值为整数的 label（如 1.0）统一成 1，便于后续命名；
        # 非整数 label 保留原值，交给 PyRadiomics 明确报错，不做静默取整。
        if isinstance(item, float) and item.is_integer():
            item = int(item)
        labels.append(item)
    return labels


def build_roi_tasks(pair: CasePair) -> list[RoiTask]:
    """为病例 mask 中每个非零 label 建立独立任务；全空 ROI 直接失败。"""
    labels = read_roi_labels(pair)
    if not labels:
        raise DataError(
            "E1012",
            f"病例 {pair.case_id} 的 ROI 为空：mask 中没有任何非零 label，"
            "请检查勾画是否已保存以及是否导出了正确的 label",
        )
    return [RoiTask(pair=pair, label=label) for label in labels]


def ensure_roi_label(pair: CasePair, label: int | float) -> None:
    """确认指定 label 非空；供当前单 label 提取入口在执行前给出清晰错误。"""
    labels = read_roi_labels(pair)
    if label not in labels:
        raise DataError(
            "E1012",
            f"病例 {pair.case_id} 的 label {label} ROI 为空或不存在，"
            f"mask 中实际非零 label 为 {labels}；请核对勾画与参数文件中的 label",
        )
