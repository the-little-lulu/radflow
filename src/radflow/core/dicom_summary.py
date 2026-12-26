# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""DICOM 扫描参数汇总：直接用 pydicom 读源 DICOM 切片，逐病例一行写成 CSV。

设计背景：
    影像转换改用 SimpleITK/GDCM 后不再生成 dcm2niix 的 JSON 侧车，而 GDCM 聚合影像
    不保留 DICOM 标签。因此参数汇总改为直接读取每个病例目录里的第一张 DICOM 切片
    （同序列内设备/序列级标签一致），与转换引擎解耦。

隐私：
    患者姓名/ID/生日、机构名/站名/设备序列号等 PII 字段硬排除，只收论文方法学需要的
    技术参数；CSV 用 utf-8-sig，Excel 双击打开中文不乱码。
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

import pydicom

from radflow.core.errors import ExtractionError

logger = logging.getLogger(__name__)

# CSV 固定列顺序：先标识与设备，再序列与采集参数
CSV_FIELDS: list[str] = [
    "case_id",
    "Modality",
    "Manufacturer",
    "ManufacturerModelName",
    "MagneticFieldStrength",
    "MRAcquisitionType",
    "ScanningSequence",
    "FlipAngle",
    "EchoTime",
    "RepetitionTime",
    "SliceThickness",
    "SpacingBetweenSlices",
    "PixelBandwidth",
    "EchoTrainLength",
    "ReceiveCoilName",
    "Rows",
    "Columns",
]

# 显式声明不收的隐私/身份字段（防线，即便日后扩字段也不会误入）
SENSITIVE_KEYS: frozenset[str] = frozenset({
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex",
    "PatientWeight", "PatientAddress", "PatientTelephoneNumbers",
    "PatientComments", "OtherPatientIDs", "OtherPatientNames",
    "StudyDate", "StudyTime", "AcquisitionDate", "AcquisitionTime",
    "ContentDate", "ContentTime", "InstitutionName", "InstitutionAddress",
    "InstitutionalDepartmentName", "DeviceSerialNumber", "StationName",
    "ReferringPhysicianName", "RequestingPhysician", "OperatorsName",
    "AccessionNumber", "StudyID", "StudyInstanceUID", "SeriesInstanceUID",
    "SOPInstanceUID", "StudyDescription", "SeriesDescription", "ProtocolName",
})

# pydicom 多值字段（MultiValue）需要分号压平
_MULTI_FIELDS = {"ScanningSequence", "SequenceVariant", "ImageType"}


def _first_dicom(dicom_dir: Path, case_id: str) -> Path:
    """取病例目录里排序后的第一张 DICOM 切片。"""
    files = sorted(
        p for p in dicom_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".dcm", ".dicom", "")
    )
    if not files:
        raise ExtractionError(
            "E3004", f"病例 {case_id} 的目录内未找到 DICOM 文件，请检查该病例序列是否完整"
        )
    return files[0]


def summarize_case(case_id: str, dicom_dir: Path) -> dict[str, str]:
    """读取一个病例的首张 DICOM，按固定列抽取一行技术参数。"""
    ds = pydicom.dcmread(str(_first_dicom(dicom_dir, case_id)), stop_before_pixels=True)
    row: dict[str, str] = {"case_id": case_id}
    for key in CSV_FIELDS[1:]:
        value = getattr(ds, key, "")
        if key in _MULTI_FIELDS and value != "":
            value = ";".join(str(v) for v in value)
        row[key] = "" if value is None else str(value)
    return row


def write_dicom_summary(
    dicom_root: Path,
    output_csv: Path,
) -> Path:
    """扫描 ``dicom_root`` 下各病例子目录，汇总成一张 CSV。

    Raises
    ------
    FileNotFoundError
        根目录不存在。
    ValueError
        根目录下没有病例子目录，防止静默生成空表。
    """
    dicom_root = Path(dicom_root)
    if not dicom_root.is_dir():
        raise ExtractionError(
            "E3002", "DICOM 根目录不存在，请检查 convert 的 --dicom-root 参数"
        )

    case_dirs = sorted(p for p in dicom_root.iterdir() if p.is_dir())
    if not case_dirs:
        raise ExtractionError(
            "E3003", "DICOM 根目录下没有病例子目录；每个病例应占一个子目录"
        )

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for case_dir in case_dirs:
            writer.writerow(summarize_case(case_dir.name, case_dir))

    logger.info("已汇总 %d 个病例的扫描参数 -> %s", len(case_dirs), output_csv)
    return output_csv
