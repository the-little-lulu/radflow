# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""NIfTI 头信息脱敏检查脚本。

用途：公开数据或提交测试数据前，检查 NIfTI 头中可能残留的患者信息。
NIfTI 主要风险字段：descrip、aux_file；DICOM 转换残留常出现在这两个字段。

用法：
    python scripts/check_nii_privacy.py <目录或文件路径>

退出码：0 = 通过；1 = 发现可疑字段；2 = 调用错误。
"""
from __future__ import annotations

import sys
from pathlib import Path

RISK_FIELDS = ("descrip", "aux_file")
# 常见干净默认值
CLEAN_VALUES = {"", b"", b"\x00" * 18}


def check_one(path: Path) -> list[str]:
    """检查单个 NIfTI 文件，返回告警信息列表。"""
    import nibabel as nib
    import numpy as np

    img = nib.load(str(path))
    header = img.header
    warnings: list[str] = []
    for field in RISK_FIELDS:
        try:
            value = header[field]
        except (KeyError, ValueError):
            continue
        raw = np.asarray(value).tobytes()
        stripped = raw.rstrip(b"\x00").decode("utf-8", errors="ignore").strip()
        if stripped:
            warnings.append(f"{path.name}: 字段 {field} 非空（{len(stripped)} 字符），请人工核查")
    return warnings


def main(target: str) -> int:
    root = Path(target)
    if not root.exists():
        print(f"路径不存在: {root}")
        return 2
    files = [root] if root.is_file() else sorted(
        list(root.rglob("*.nii.gz")) + list(root.rglob("*.nii"))
    )
    if not files:
        print("未找到 NIfTI 文件")
        return 2

    all_warnings: list[str] = []
    for f in files:
        all_warnings.extend(check_one(f))

    if all_warnings:
        print("发现疑似患者信息残留：")
        for w in all_warnings:
            print("  [警告]", w)
        print("\n请清空 descrip/aux_file 字段后再公开数据。")
        return 1
    print(f"[OK] 共检查 {len(files)} 个文件，未发现风险字段。")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python scripts/check_nii_privacy.py <目录或文件路径>")
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
