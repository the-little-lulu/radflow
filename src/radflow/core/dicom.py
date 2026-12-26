# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""DICOM 序列转 NIfTI，并在写出前清除已知隐私元数据（不等同于完整去标识化）。

GDCM 无法识别序列时该病例转换失败；不修改输入文件名或原始目录。
输出统一命名为 <病例ID>.nii.gz，病例 ID 取子目录名。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import SimpleITK as sitk

from radflow.core.errors import ExtractionError

logger = logging.getLogger(__name__)

# 写出前尝试清除的已知隐私标签（SimpleITK DICOM 标签键）；不覆盖全部身份信息
_PRIVATE_TAGS = (
    "0010|0010",  # Patient Name
    "0010|0020",  # Patient ID
    "0010|0030",  # Patient Birth Date
    "0010|0040",  # Patient Sex
    "0010|1000",  # Other Patient IDs
    "0010|1001",  # Other Patient Names
    "0010|1040",  # Patient Address
    "0010|2154",  # Patient Telephone Numbers
    "0010|4000",  # Patient Comments
    "0008|0050",  # Accession Number
    "0008|0090",  # Referring Physician's Name
    "0008|1030",  # Study Description
    "0008|103E",  # Series Description
    "0018|1030",  # Protocol Name
    "0008|0080",  # Institution Name
    "0008|0081",  # Institution Address
    "0008|1040",  # Institutional Department Name
    "0008|1010",  # Station Name
    "0008|1070",  # Operators' Name
    "0032|1032",  # Requesting Physician
    "0018|1000",  # Device Serial Number
    "0008|0020",  # Study Date
    "0008|0030",  # Study Time
    "0008|0022",  # Acquisition Date
    "0008|0032",  # Acquisition Time
    "0008|0023",  # Content Date
    "0008|0033",  # Content Time
    "0020|0010",  # Study ID
    "0020|000D",  # Study Instance UID
    "0020|000E",  # Series Instance UID
    "0008|0018",  # SOP Instance UID
)


@dataclass
class ConversionResult:
    """单个 DICOM 目录的转换结果。"""

    case_id: str
    dicom_dir: Path
    output_dir: Path
    nifti_files: list[Path]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    cleared_tags: list[str] = field(default_factory=list)
    error_code: str | None = None

    @property
    def succeeded(self) -> bool:
        """产出至少一个 NIfTI 即视为成功。"""
        return self.returncode == 0 and len(self.nifti_files) > 0


def readdcm(filepath: Path, case_id: str | None = None) -> sitk.Image:
    """用 GDCM 读入一个 DICOM 序列目录。"""
    reader = sitk.ImageSeriesReader()
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    series_file_names = reader.GetGDCMSeriesFileNames(str(filepath))
    if not series_file_names:
        safe_case_id = case_id or Path(filepath).name
        raise ExtractionError(
            "E3001",
            f"病例 {safe_case_id}：GDCM 未识别到 DICOM 序列，请确认该目录为完整 DICOM 序列",
        )
    reader.SetFileNames(series_file_names)
    return reader.Execute()


def _anonymize(image: sitk.Image) -> list[str]:
    """清除影像元数据中的已知隐私标签，返回被清除的标签列表。"""
    cleared: list[str] = []
    for tag in _PRIVATE_TAGS:
        if image.HasMetaDataKey(tag):
            image.EraseMetaData(tag)
            cleared.append(tag)
    return cleared


def convert_dicom_dir(
    dicom_dir: Path,
    output_dir: Path,
    case_id: str,
    anonymize: bool = True,
    compress: bool = True,
) -> ConversionResult:
    """把一个病例的 DICOM 序列目录转换为 ``<case_id>.nii.gz``。

    失败不抛异常、不中断整批，返回 returncode=1 的结果，由上层报告。
    """
    dicom_dir = Path(dicom_dir)
    output_dir = Path(output_dir)
    if not dicom_dir.is_dir():
        raise ExtractionError(
            "E3002", f"病例 {case_id} 的 DICOM 目录不存在，请检查输入目录"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    out_path = output_dir / f"{case_id}.nii.gz" if compress else output_dir / f"{case_id}.nii"
    if out_path.exists():
        reason = (
            f"病例 {case_id} 的转换目标已存在：{out_path.name}；"
            "为避免覆盖原始 NIfTI，本次拒绝写入。请先确认并移走旧文件后重跑"
        )
        logger.error(reason)
        return ConversionResult(
            case_id=case_id,
            dicom_dir=dicom_dir,
            output_dir=output_dir,
            nifti_files=[],
            returncode=1,
            stderr=reason,
            error_code="E3009",
        )

    cleared: list[str] = []

    try:
        image = readdcm(dicom_dir, case_id=case_id)
        if anonymize:
            cleared = _anonymize(image)
        sitk.WriteImage(image, str(out_path), useCompression=compress)
    except Exception as exc:
        # 第三方异常文本可能夹带含患者姓名的绝对路径，只保留去掉病例目录后的摘要。
        safe_message = str(exc).replace(str(dicom_dir), "<DICOM_CASE_DIR>")
        safe_message = safe_message.replace(dicom_dir.as_posix(), "<DICOM_CASE_DIR>")
        logger.error("病例 %s 转换失败: %s", case_id, safe_message)
        return ConversionResult(
            case_id=case_id,
            dicom_dir=dicom_dir,
            output_dir=output_dir,
            nifti_files=[],
            returncode=1,
            stderr=safe_message,
            error_code=getattr(exc, "code", None) or "E3008",
        )

    produced = [out_path] if out_path.is_file() else []
    logger.info("病例 %s 转换完成，产物 %s，清除隐私标签 %d 个",
                case_id, out_path.name, len(cleared))
    return ConversionResult(
        case_id=case_id,
        dicom_dir=dicom_dir,
        output_dir=output_dir,
        nifti_files=produced,
        returncode=0,
        cleared_tags=cleared,
    )


def convert_dicom_batch(
    dicom_root: Path,
    output_dir: Path,
    anonymize: bool = True,
) -> list[ConversionResult]:
    """批量转换：``dicom_root`` 下每个子目录视为一个病例，子目录名即病例 ID。"""
    dicom_root = Path(dicom_root)
    if not dicom_root.is_dir():
        raise ExtractionError(
            "E3002", "DICOM 根目录不存在，请检查 convert 命令的 --dicom-root"
        )

    case_dirs = sorted(p for p in dicom_root.iterdir() if p.is_dir())
    if not case_dirs:
        raise ExtractionError(
            "E3003", "DICOM 根目录下没有病例子目录；每个病例应占一个子目录"
        )

    return [
        convert_dicom_dir(
            dicom_dir=case_dir,
            output_dir=output_dir,
            case_id=case_dir.name,
            anonymize=anonymize,
        )
        for case_dir in case_dirs
    ]
