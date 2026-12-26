# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""两位评价者特征表的 ICC(2,1) 计算与稳定性特征筛选。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from radflow.core.config import ProjectConfig
from radflow.core.errors import SelectionError
from radflow.core.output_layout import prepare_output_dir

ICC_COLUMNS = ["feature", "n", "n_reader_a", "n_reader_b", "icc", "selected", "reason"]


def load_reader_table(path: str | Path, source: str) -> pd.DataFrame:
    """读取特征表并检查 ID 是否缺失、为空或重复。

    可运行示例
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "a.csv"
    ...     _ = path.write_text("ID,f1\\n1,2\\n2,3\\n", encoding="utf-8")
    ...     load_reader_table(path, "A").shape
    (2, 2)
    """
    path = Path(path)
    if not path.is_file():
        raise SelectionError("E5004", f"{source} 的特征表不存在: {path}")
    try:
        table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001 统一转为用户可读错误
        raise SelectionError("E5004", f"无法读取{source}的 CSV {path.name}: {exc}") from exc
    if "ID" not in table.columns:
        raise SelectionError("E5004", f"{source}的特征表缺少 ID 列")
    if table["ID"].str.strip().eq("").any():
        raise SelectionError("E5004", f"{source}的特征表存在空 ID")
    duplicated = table.loc[table["ID"].duplicated(), "ID"].tolist()[:10]
    if duplicated:
        raise SelectionError("E5004", f"{source}的特征表存在重复 ID: {duplicated}")
    if table.shape[1] < 2:
        raise SelectionError("E5004", f"{source}的特征表除 ID 外没有特征列")
    return table


def _check_numeric(table: pd.DataFrame, features: list[str], source: str) -> None:
    """确认指定列均为有限数值，否则指出首个无效 ID。"""
    for feature in features:
        values = pd.to_numeric(table[feature], errors="coerce").to_numpy(dtype=float)
        invalid = ~np.isfinite(values)
        if invalid.any():
            bad_ids = table.loc[invalid, "ID"].tolist()[:10]
            raise SelectionError(
                "E5004",
                f"{source}的特征 {feature} 含缺失、非数值或无穷值；首个 ID: {bad_ids}",
            )


def _icc_2_1(values: np.ndarray) -> tuple[float, str]:
    """对 n×2 矩阵计算双向随机、绝对一致、单次测量 ICC。"""
    n = values.shape[0]
    centered = values - values.mean()
    scale = float(np.max(np.abs(centered)))
    if not np.isfinite(scale) or scale == 0.0:
        return np.nan, "zero_variance"
    values = centered / scale

    row_means = values.mean(axis=1)
    column_means = values.mean(axis=0)
    grand_mean = values.mean()
    msb = 2.0 * float(np.sum((row_means - grand_mean) ** 2)) / (n - 1)
    msj = n * float(np.sum((column_means - grand_mean) ** 2))
    residual = values - row_means[:, None] - column_means[None, :] + grand_mean
    mse = float(np.sum(residual**2) / (n - 1))
    denominator = msb + mse + 2.0 * (msj - mse) / n
    if not np.isfinite(denominator) or denominator <= 0.0:
        return np.nan, "icc_undefined"
    icc = float((msb - mse) / denominator)
    if not np.isfinite(icc):
        return np.nan, "icc_undefined"
    return icc, ""


def icc_table(
    reader_a: pd.DataFrame,
    reader_b: pd.DataFrame,
    threshold: float = 0.75,
) -> pd.DataFrame:
    """按 ID 对齐两份表，逐特征计算 ICC，并标记是否严格大于阈值。

    可运行示例
    --------
    >>> a = pd.DataFrame({"ID": ["1", "2", "3"], "f1": [1.0, 2.0, 3.0]})
    >>> b = pd.DataFrame({"ID": ["1", "2", "3"], "f1": [1.1, 1.9, 3.1]})
    >>> result = icc_table(a, b)
    >>> bool(result.loc[0, "selected"])
    True
    """
    if not 0.0 <= threshold <= 1.0:
        raise SelectionError("E5004", "ICC 阈值必须位于 0 到 1 之间")
    if "ID" not in reader_a.columns or "ID" not in reader_b.columns:
        raise SelectionError("E5004", "两份特征表都必须包含 ID 列；当前缺少 ID")
    if reader_a["ID"].str.strip().eq("").any() or reader_b["ID"].str.strip().eq("").any():
        raise SelectionError("E5004", "两份特征表均不得包含空 ID")
    if reader_a["ID"].duplicated().any() or reader_b["ID"].duplicated().any():
        raise SelectionError("E5004", "两份特征表均不得包含重复 ID")
    ids_a = reader_a["ID"].tolist()
    ids_b = reader_b["ID"].tolist()
    ids_b_set = set(ids_b)
    ids = [case_id for case_id in ids_a if case_id in ids_b_set]
    if len(ids) < 2:
        raise SelectionError(
            "E5004",
            f"两位评价者至少需要 2 个共同 ID；当前共同 ID 数为 {len(ids)}",
        )

    features = [column for column in reader_a.columns if column != "ID"]
    b_features = [column for column in reader_b.columns if column != "ID"]
    if not features:
        raise SelectionError("E5004", "特征表除 ID 外没有特征列")
    if set(features) != set(b_features):
        missing = sorted(set(features) - set(b_features))[:10]
        extra = sorted(set(b_features) - set(features))[:10]
        raise SelectionError("E5004", f"特征列不一致；B 缺少: {missing}；B 额外: {extra}")

    aligned_a = reader_a.set_index("ID", drop=False).loc[ids]
    aligned_b = reader_b.set_index("ID", drop=False).loc[ids]
    _check_numeric(aligned_a, features, "评价者 A 的共同 ID 数据")
    _check_numeric(aligned_b, features, "评价者 B 的共同 ID 数据")
    rows: list[dict[str, object]] = []
    for feature in features:
        values = np.column_stack(
            [
                pd.to_numeric(aligned_a[feature]).to_numpy(dtype=float),
                pd.to_numeric(aligned_b[feature]).to_numpy(dtype=float),
            ]
        )
        icc, reason = _icc_2_1(values)
        rows.append(
            {
                "feature": feature,
                "n": len(ids),
                "n_reader_a": len(ids_a),
                "n_reader_b": len(ids_b),
                "icc": icc,
                "selected": bool(np.isfinite(icc) and icc > threshold),
                "reason": reason,
            }
        )
    result = pd.DataFrame(rows, columns=ICC_COLUMNS)
    result.attrs.update(
        {
            "n_reader_a": len(ids_a),
            "n_reader_b": len(ids_b),
            "n_common": len(ids),
            "reader_a_only": len(set(ids_a) - set(ids_b)),
            "reader_b_only": len(set(ids_b) - set(ids_a)),
        }
    )
    return result


def write_selected_main(
    main_table: pd.DataFrame,
    selected_features: list[str],
    output_path: Path,
) -> Path:
    """从主特征表保留 ID 和指定特征，保持原有病例顺序。"""
    missing = [feature for feature in selected_features if feature not in main_table.columns]
    if missing:
        raise SelectionError("E5004", f"主特征表缺少待保留特征: {missing[:10]}")
    _check_numeric(main_table, selected_features, "主特征表")
    main_table[["ID", *selected_features]].to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def run_icc(
    cfg: ProjectConfig,
    reader1: str | Path,
    reader2: str | Path,
    main_features: str | Path,
    threshold: float = 0.75,
    output_filename: str | None = None,
) -> tuple[Path, dict[str, int]]:
    """只输出 ICC 筛选后的完整主特征表，并返回 ID 对齐计数。

    输出文件名默认与评价者 A 的特征表完全一致；批量处理时由调用方显式
    传入同一个文件名，确保 Read A、Read B、ICC_after 三处名称一致。
    """
    table_a = load_reader_table(reader1, "评价者 A")
    table_b = load_reader_table(reader2, "评价者 B")
    result = icc_table(table_a, table_b, threshold)
    selected = result.loc[result["selected"], "feature"].tolist()
    if not selected:
        raise SelectionError("E5004", f"没有特征满足 ICC > {threshold}；未生成空的主特征表")

    main_table = load_reader_table(main_features, "主特征表")
    output_dir = prepare_output_dir(cfg, "features", "ICC_after")
    output_name = Path(output_filename).name if output_filename else Path(reader1).name
    selected_path = output_dir / output_name
    write_selected_main(main_table, selected, selected_path)
    alignment = {key: int(value) for key, value in result.attrs.items()}
    alignment["n_selected"] = len(selected)
    return selected_path, alignment


@dataclass
class ICCBatchResult:
    """批量 ICC 的输出、逐表失败和未配对表。"""

    outputs: list[tuple[str, Path, dict[str, int]]]
    failures: list[tuple[str, str]]
    unmatched_a: list[str]
    unmatched_b: list[str]


def _table_index(directory: Path, source: str) -> dict[str, Path]:
    """按完整文件名建立索引；不做去后缀、大小写转换或模糊匹配。"""
    if not directory.is_dir():
        raise SelectionError("E5004", f"{source}的特征表目录不存在: {directory}")
    index = {path.name: path for path in sorted(directory.glob("*.csv"), key=lambda item: item.name)}
    if not index:
        raise SelectionError("E5004", f"{source}目录中没有 CSV 特征表: {directory}")
    return index


def run_icc_batch(
    cfg: ProjectConfig,
    reader1: str | Path,
    reader2: str | Path,
    main_features: str | Path | None = None,
    threshold: float = 0.75,
) -> ICCBatchResult:
    """按完全相同的文件名逐表计算 ICC，并以同名写入 ICC_after。"""
    path_a = Path(reader1)
    path_b = Path(reader2)
    if path_a.is_file() and path_b.is_file():
        if path_a.name != path_b.name:
            raise SelectionError(
                "E5004",
                f"两位评价者的特征表文件名必须完全一致：{path_a.name} 与 {path_b.name}",
            )
        main_path = Path(main_features) if main_features is not None else path_a
        selected_path, alignment = run_icc(
            cfg,
            path_a,
            path_b,
            main_path,
            threshold=threshold,
            output_filename=path_a.name,
        )
        return ICCBatchResult([(path_a.name, selected_path, alignment)], [], [], [])
    if not path_a.is_dir() or not path_b.is_dir():
        raise SelectionError("E5004", "--reader1/--reader2 必须同时为 CSV 文件或同时为目录")

    index_a = _table_index(path_a, "评价者 A")
    index_b = _table_index(path_b, "评价者 B")
    if main_features is None:
        index_main = index_a
    else:
        main_path = Path(main_features)
        if not main_path.is_dir():
            raise SelectionError("E5004", "批量 ICC 的 --main-features 必须是目录")
        index_main = _table_index(main_path, "主特征表")

    common = sorted(set(index_a) & set(index_b))
    unmatched_a = sorted(name for name in index_a if name not in index_b)
    unmatched_b = sorted(name for name in index_b if name not in index_a)
    if not common:
        raise SelectionError("E5004", "两位评价者目录中没有文件名完全一致的 CSV 特征表")

    outputs: list[tuple[str, Path, dict[str, int]]] = []
    failures: list[tuple[str, str]] = []
    for name in common:
        main_path = index_main.get(name)
        if main_path is None:
            failures.append((name, f"主特征表目录缺少同名文件 {name}"))
            continue
        try:
            selected_path, alignment = run_icc(
                cfg,
                index_a[name],
                index_b[name],
                main_path,
                threshold=threshold,
                output_filename=name,
            )
        except SelectionError as exc:
            failures.append((name, str(exc)))
            continue
        outputs.append((name, selected_path, alignment))
    return ICCBatchResult(outputs, failures, unmatched_a, unmatched_b)
