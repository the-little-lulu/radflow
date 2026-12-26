# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""DeLong placement values、AUC 95% 置信区间与成对 AUC 检验。"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from radflow.core.errors import ModelingError


def delong_auc_ci(
    y_true: np.ndarray, y_score: np.ndarray, confidence: float = 0.95
) -> tuple[float, float, float]:
    """用 DeLong placement values 计算 AUC 及正态近似 95% 置信区间。"""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    positive = y_score[y_true == 1]
    negative = y_score[y_true == 0]
    if positive.size < 2 or negative.size < 2:
        raise ModelingError("E6002", "DeLong 置信区间需要正负类各至少 2 个病例")

    comparisons = (
        (positive[:, None] > negative[None, :]).astype(float)
        + 0.5 * (positive[:, None] == negative[None, :]).astype(float)
    )
    v10 = comparisons.mean(axis=1)
    v01 = comparisons.mean(axis=0)
    auc = float(roc_auc_score(y_true, y_score))
    variance = (
        float(np.var(v10, ddof=1)) / positive.size
        + float(np.var(v01, ddof=1)) / negative.size
    )
    standard_error = float(np.sqrt(max(variance, 0.0)))
    z_value = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    margin = z_value * standard_error
    return auc, max(0.0, auc - margin), min(1.0, auc + margin)


def delong_paired_test(
    y_true: np.ndarray,
    y_score_a: np.ndarray,
    y_score_b: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """对同一批病例上的两个相关 AUC 做双侧 DeLong 检验。

    返回 AUC A、AUC B、AUC A-B、z 统计量与 P 值。两个分数必须来自
    相同病例和相同结局，样本顺序由调用方在进入本函数前对齐。
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score_a = np.asarray(y_score_a, dtype=float)
    y_score_b = np.asarray(y_score_b, dtype=float)
    if y_true.ndim != 1 or y_score_a.shape != y_true.shape or y_score_b.shape != y_true.shape:
        raise ModelingError("E6002", "成对 DeLong 检验要求结局和两个预测分数均为等长一维数组")
    if not np.isfinite(y_score_a).all() or not np.isfinite(y_score_b).all():
        raise ModelingError("E6002", "成对 DeLong 检验的预测概率不得包含 NaN 或无穷值")

    positive_mask = y_true == 1
    negative_mask = y_true == 0
    positive_count = int(positive_mask.sum())
    negative_count = int(negative_mask.sum())
    if positive_count < 2 or negative_count < 2:
        raise ModelingError("E6002", "成对 DeLong 检验需要正负类各至少 2 个病例")

    placement_positive: list[np.ndarray] = []
    placement_negative: list[np.ndarray] = []
    auc_values: list[float] = []
    for score in (y_score_a, y_score_b):
        positive = score[positive_mask]
        negative = score[negative_mask]
        comparisons = (
            (positive[:, None] > negative[None, :]).astype(float)
            + 0.5 * (positive[:, None] == negative[None, :]).astype(float)
        )
        v10 = comparisons.mean(axis=1)
        v01 = comparisons.mean(axis=0)
        placement_positive.append(v10)
        placement_negative.append(v01)
        auc_values.append(float(v10.mean()))

    v10_matrix = np.column_stack(placement_positive)
    v01_matrix = np.column_stack(placement_negative)
    covariance = (
        np.cov(v10_matrix, rowvar=False, ddof=1) / positive_count
        + np.cov(v01_matrix, rowvar=False, ddof=1) / negative_count
    )
    variance_difference = float(
        covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1]
    )
    difference = auc_values[0] - auc_values[1]
    if variance_difference <= 1.0e-15:
        if abs(difference) <= 1.0e-12:
            return auc_values[0], auc_values[1], difference, 0.0, 1.0
        raise ModelingError("E6002", "两个 AUC 的差值方差为零但 AUC 不相等，无法计算 DeLong 检验")

    standard_error = float(np.sqrt(variance_difference))
    z_value = difference / standard_error
    p_value = float(2.0 * norm.sf(abs(z_value)))
    return auc_values[0], auc_values[1], difference, z_value, p_value
