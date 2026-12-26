# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""提取前的影像预处理与最终结果保存。

启用的步骤按 N4 偏置校正、完整影像重采样、整幅影像灰度归一化的顺序执行。
默认只在内存中处理，不写中间 NIfTI，也不修改输入文件或 ROI；显式传入输出
目录时，保存最终 image/mask 成对结果。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import SimpleITK as sitk

from radflow.core.errors import DataError, ExtractionError
from radflow.core.io import CasePair

Label = int | float
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class N4Settings:
    """固定 N4 与 Otsu 参数。"""

    otsu_bins: int
    max_iterations: tuple[int, ...]
    convergence_threshold: float
    spline_order: int
    wiener_filter_noise: float
    bias_field_fwhm: float
    geometry_atol: float


@dataclass(frozen=True)
class PreprocessSettings:
    """内存预处理参数；N4 与重采样可按研究方案启用或跳过。"""

    spacing: tuple[float, float, float] | None
    interpolator: str | None
    zscore_scope: str
    zscore_ddof: int
    n4: N4Settings | None
    normalization_method: str = "zscore"
    geometry_atol: float = 1.0e-6

@dataclass(frozen=True)
class PreprocessOutput:
    """最终派生 image/mask 的独立输出目录。"""

    image_dir: Path
    mask_dir: Path


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} 必须是映射")
    return value


def _required(mapping: Mapping[str, Any], key: str, name: str) -> Any:
    if key not in mapping:
        raise ValueError(f"缺少必填项 {name}.{key}")
    return mapping[key]


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须是正整数")
    return value


def _nonnegative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数值")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} 必须是有限的非负数")
    return number


def _optional_section(
    section: Mapping[str, Any], key: str, name: str
) -> Mapping[str, Any] | None:
    """缺省或 enabled: false 的步骤返回 None。"""
    if key not in section:
        return None
    raw = _mapping(section[key], name)
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"{name}.enabled 必须是 true/false")
    return raw if enabled else None


def _parse_n4_settings(raw: Mapping[str, Any]) -> N4Settings:
    iterations = _required(raw, "max_iterations", "n4")
    if not isinstance(iterations, list) or len(iterations) != 4:
        raise ValueError("n4.max_iterations 必须包含 4 个正整数")
    return N4Settings(
        otsu_bins=_positive_int(_required(raw, "otsu_bins", "n4"), "n4.otsu_bins"),
        max_iterations=tuple(
            _positive_int(item, "n4.max_iterations") for item in iterations
        ),
        convergence_threshold=_nonnegative_float(
            _required(raw, "convergence_threshold", "n4"),
            "n4.convergence_threshold",
        ),
        spline_order=_positive_int(
            _required(raw, "spline_order", "n4"), "n4.spline_order"
        ),
        wiener_filter_noise=_nonnegative_float(
            _required(raw, "wiener_filter_noise", "n4"),
            "n4.wiener_filter_noise",
        ),
        bias_field_fwhm=_nonnegative_float(
            _required(raw, "bias_field_fwhm", "n4"),
            "n4.bias_field_fwhm",
        ),
        geometry_atol=_nonnegative_float(
            _required(raw, "geometry_atol", "n4"), "n4.geometry_atol"
        ),
    )


def _parse_resample_settings(
    raw: Mapping[str, Any],
) -> tuple[tuple[float, float, float], str]:
    spacing_raw = _required(raw, "spacing", "resample")
    if not isinstance(spacing_raw, list) or len(spacing_raw) != 3:
        raise ValueError("resample.spacing 必须包含 3 个正数")
    spacing = tuple(
        _nonnegative_float(item, "resample.spacing") for item in spacing_raw
    )
    if any(value <= 0 for value in spacing):
        raise ValueError("resample.spacing 必须全部大于 0")
    interpolator = _required(raw, "interpolator", "resample")
    if not isinstance(interpolator, str) or not isinstance(
        getattr(sitk, interpolator, None), int
    ):
        raise ValueError("resample.interpolator 必须是有效的 SimpleITK 插值器名称")
    return (
        (float(spacing[0]), float(spacing[1]), float(spacing[2])),
        interpolator,
    )


def _parse_normalization(section: Mapping[str, Any]) -> tuple[str, str, int]:
    has_new = "normalization" in section
    has_legacy = "zscore" in section
    if has_new and has_legacy:
        raise ValueError("preprocessing.normalization 与旧版 zscore 段不能同时配置")

    if not has_new and not has_legacy:
        return "none", "whole_image", 1

    if has_legacy:
        raw = _mapping(section["zscore"], "preprocessing.zscore")
        method = "zscore"
        config_name = "zscore"
    else:
        raw = _mapping(section["normalization"], "preprocessing.normalization")
        method = _required(raw, "method", "normalization")
        if not isinstance(method, str) or method not in {
            "zscore",
            "minus1_1",
            "zero_255",
            "none",
        }:
            raise ValueError(
                "normalization.method 仅支持 zscore、minus1_1、zero_255、none"
            )
        config_name = "normalization"

    scope = raw.get("scope", "whole_image")
    if scope != "whole_image":
        raise ValueError(f"{config_name}.scope 当前仅支持 whole_image")
    ddof = raw.get("ddof", 1)
    if method == "zscore" and (
        isinstance(ddof, bool) or not isinstance(ddof, int) or ddof != 1
    ):
        raise ValueError(f"{config_name}.ddof 当前仅支持 1（样本标准差 N-1）")
    return method, str(scope), 1


def parse_preprocess_settings(raw: Any) -> PreprocessSettings | None:
    """解析 radflow.preprocessing；没有该段时返回 None。"""
    if raw is None:
        return None
    root = _mapping(raw, "radflow")
    section = _mapping(
        _required(root, "preprocessing", "radflow"), "radflow.preprocessing"
    )

    n4_raw = _optional_section(section, "n4", "preprocessing.n4")
    n4 = _parse_n4_settings(n4_raw) if n4_raw is not None else None

    resample_raw = _optional_section(section, "resample", "preprocessing.resample")
    if resample_raw is None:
        spacing = None
        interpolator = None
        geometry_atol = n4.geometry_atol if n4 is not None else 1.0e-6
    else:
        spacing, interpolator = _parse_resample_settings(resample_raw)
        geometry_atol = (
            n4.geometry_atol
            if n4 is not None
            else _nonnegative_float(
                resample_raw.get("geometry_atol", 1.0e-6),
                "resample.geometry_atol",
            )
        )

    normalization_method, zscore_scope, zscore_ddof = _parse_normalization(section)

    return PreprocessSettings(
        spacing=spacing,
        interpolator=interpolator,
        zscore_scope=zscore_scope,
        zscore_ddof=zscore_ddof,
        n4=n4,
        normalization_method=normalization_method,
        geometry_atol=geometry_atol,
    )

def _verify_n4_geometry(
    reference: sitk.Image, corrected: sitk.Image, atol: float, case_id: str
) -> None:
    """确认 N4 没有改变影像网格。"""
    valid = (
        corrected.GetDimension() == 3
        and corrected.GetSize() == reference.GetSize()
        and np.allclose(
            corrected.GetSpacing(), reference.GetSpacing(), rtol=0.0, atol=atol
        )
        and np.allclose(
            corrected.GetOrigin(), reference.GetOrigin(), rtol=0.0, atol=atol
        )
        and np.allclose(
            corrected.GetDirection(), reference.GetDirection(), rtol=0.0, atol=atol
        )
    )
    if not valid:
        raise ExtractionError(
            "E3013", f"病例 {case_id} 的 N4 输出几何与输入不一致，已中止该病例预处理"
        )


def n4_correct(image: sitk.Image, settings: N4Settings, case_id: str) -> sitk.Image:
    """在内存中执行 Otsu 前景估计与固定参数 N4 偏置校正。"""
    try:
        float_image = sitk.Cast(image, sitk.sitkFloat32)
        otsu_mask = sitk.OtsuThreshold(float_image, 0, 1, settings.otsu_bins)
        corrector = sitk.N4BiasFieldCorrectionImageFilter()
        corrector.SetMaximumNumberOfIterations(list(settings.max_iterations))
        corrector.SetConvergenceThreshold(settings.convergence_threshold)
        corrector.SetSplineOrder(settings.spline_order)
        corrector.SetWienerFilterNoise(settings.wiener_filter_noise)
        corrector.SetBiasFieldFullWidthAtHalfMaximum(settings.bias_field_fwhm)
        corrected = corrector.Execute(float_image, otsu_mask)
        corrected = sitk.Cast(corrected, sitk.sitkFloat32)
        _verify_n4_geometry(image, corrected, settings.geometry_atol, case_id)
        return corrected
    except ExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001 第三方异常统一归入单例 N4 失败
        raise ExtractionError(
            "E3013", f"病例 {case_id} N4 偏置校正失败: {exc}"
        ) from exc


def _full_image_size(
    size: tuple[int, ...],
    original_spacing: tuple[float, ...],
    target_spacing: tuple[float, float, float],
) -> list[int]:
    """按完整物理视野计算输出尺寸；向上取整，避免末端被裁掉。"""
    raw = np.asarray(size, dtype=np.float64) * np.asarray(
        original_spacing, dtype=np.float64
    ) / np.asarray(target_spacing, dtype=np.float64)
    # 减去极小的浮点误差，避免整数比值因 196.00000000000003 被错误进位。
    new_size = np.ceil(raw - 1e-9).astype(int)
    if np.any(new_size <= 0):
        raise ExtractionError("E3011", "完整影像重采样后的尺寸存在非正值")
    return new_size.tolist()


def _resample_image(
    image: sitk.Image,
    size: list[int],
    spacing: tuple[float, float, float],
    interpolator: str,
) -> sitk.Image:
    """对完整影像执行指定插值，输出 Float32。"""
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(size)
    resampler.SetOutputSpacing(spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputPixelType(sitk.sitkFloat32)
    resampler.SetInterpolator(getattr(sitk, interpolator))
    resampler.SetDefaultPixelValue(0.0)
    return resampler.Execute(image)


def _resample_mask_to_reference(
    mask: sitk.Image,
    reference: sitk.Image,
    direction_atol: float,
) -> sitk.Image:
    """把多 label mask 最近邻重采样到影像网格；容差内视为同网格并直接复用。"""
    same_geometry = (
        mask.GetSize() == reference.GetSize()
        and mask.GetOrigin() == reference.GetOrigin()
        and mask.GetSpacing() == reference.GetSpacing()
        and np.allclose(
            mask.GetDirection(),
            reference.GetDirection(),
            rtol=0.0,
            atol=direction_atol,
        )
    )
    if same_geometry:
        return mask

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(reference.GetSize())
    resampler.SetOutputSpacing(reference.GetSpacing())
    resampler.SetOutputOrigin(reference.GetOrigin())
    resampler.SetOutputDirection(reference.GetDirection())
    resampler.SetOutputPixelType(mask.GetPixelID())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(mask)


def resample_full_image_and_mask(
    image: sitk.Image,
    mask: sitk.Image,
    settings: PreprocessSettings,
    case_id: str,
) -> tuple[sitk.Image, sitk.Image]:
    """重采样完整影像，而不是只重采样 ROI 包围盒及 pad 区域。"""
    try:
        target_spacing = settings.spacing
        if target_spacing is None or settings.interpolator is None:
            raise ValueError("resample 已启用但缺少 spacing/interpolator 配置")
        if tuple(image.GetSpacing()) == target_spacing:
            resampled_image = sitk.Cast(image, sitk.sitkFloat32)
        else:
            new_size = _full_image_size(
                image.GetSize(), image.GetSpacing(), target_spacing
            )
            resampled_image = _resample_image(
                image, new_size, target_spacing, settings.interpolator
            )
        resampled_mask = _resample_mask_to_reference(
            mask,
            resampled_image,
            direction_atol=settings.geometry_atol,
        )
    except ExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001 第三方异常由上层记为单例失败
        raise ExtractionError(
            "E3011", f"病例 {case_id} 完整影像重采样失败: {exc}"
        ) from exc

    if (
        resampled_mask.GetSize() != resampled_image.GetSize()
        or resampled_mask.GetOrigin() != resampled_image.GetOrigin()
        or resampled_mask.GetSpacing() != resampled_image.GetSpacing()
        or not np.allclose(
            resampled_mask.GetDirection(),
            resampled_image.GetDirection(),
            rtol=0.0,
            atol=settings.geometry_atol,
        )
    ):
        raise ExtractionError(
            "E3011", f"病例 {case_id} 重采样后 image 与 mask 网格不一致"
        )
    return resampled_image, resampled_mask


def zscore_whole_image(image: sitk.Image, case_id: str) -> sitk.Image:
    """使用整幅影像全部体素做 z-score；SimpleITK Normalize 的 ddof=1。"""
    try:
        normalized = sitk.Cast(sitk.Normalize(image), sitk.sitkFloat32)
        values = sitk.GetArrayViewFromImage(normalized)
        if not np.isfinite(values).all():
            raise ExtractionError(
                "E3011",
                f"病例 {case_id} 整幅影像 z-score 失败：标准差可能为 0 或存在非有限值",
            )
        return normalized
    except ExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001 第三方异常由上层记为单例失败
        raise ExtractionError(
            "E3011", f"病例 {case_id} 整幅影像 z-score 失败: {exc}"
        ) from exc


def minmax_whole_image(
    image: sitk.Image,
    case_id: str,
    method: str,
) -> sitk.Image:
    """按整幅影像最小/最大值线性缩放；恒定影像输出全 0。"""
    if method == "minus1_1":
        lower, upper, label = -1.0, 1.0, "[-1, 1]"
    elif method == "zero_255":
        lower, upper, label = 0.0, 255.0, "[0, 255]"
    else:
        raise ValueError(f"不支持的 min-max 归一化方法: {method}")

    try:
        values = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
        if not np.isfinite(values).all():
            raise ExtractionError(
                "E3011",
                f"病例 {case_id} 整幅影像 {label} 归一化失败：存在 NaN 或无穷值",
            )
        min_value = float(np.min(values))
        max_value = float(np.max(values))
        if max_value > min_value:
            normalized = lower + (values - min_value) * (
                (upper - lower) / (max_value - min_value)
            )
        else:
            normalized = np.zeros(values.shape, dtype=np.float32)
        normalized = np.asarray(normalized, dtype=np.float32)
        if not np.isfinite(normalized).all():
            raise ExtractionError(
                "E3011",
                f"病例 {case_id} 整幅影像 {label} 归一化失败：结果存在非有限值",
            )
        output = sitk.GetImageFromArray(normalized)
        output.CopyInformation(image)
        return output
    except ExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001 第三方异常由上层记为单例失败
        raise ExtractionError(
            "E3011", f"病例 {case_id} 整幅影像 {label} 归一化失败: {exc}"
        ) from exc


def normalize_whole_image(
    image: sitk.Image,
    case_id: str,
    method: str,
) -> sitk.Image:
    """执行选定的整幅影像归一化；none 仅统一为 Float32。"""
    if method == "zscore":
        return zscore_whole_image(image, case_id)
    if method in {"minus1_1", "zero_255"}:
        return minmax_whole_image(image, case_id, method)
    if method == "none":
        try:
            return sitk.Cast(image, sitk.sitkFloat32)
        except Exception as exc:  # noqa: BLE001
            raise ExtractionError(
                "E3011", f"病例 {case_id} 影像转换为 Float32 失败: {exc}"
            ) from exc
    raise ValueError(f"不支持的图像归一化方法: {method}")


def _ensure_labels_after_resampling(
    mask: sitk.Image, labels: tuple[Label, ...], case_id: str
) -> None:
    """防止小 ROI 在降采样后消失；该情况按空 ROI 中止整批。"""
    present = np.unique(sitk.GetArrayViewFromImage(mask))
    missing = [label for label in labels if label not in present]
    if missing:
        raise DataError(
            "E1012",
            f"病例 {case_id} 的 label {missing} 在重采样后为空；"
            "请核对勾画、原始层厚与重采样网格，禁止通过改写 ROI 迁就影像",
        )


DERIVED_NIFTI_SUFFIX = ".nii.gz"


def preprocessed_output_paths(
    pair: CasePair, output: PreprocessOutput
) -> tuple[Path, Path]:
    """派生影像统一命名为 ID.nii.gz，保证两个目录中的病例 ID 一一对应。"""
    return (
        Path(output.image_dir) / f"{pair.case_id}{DERIVED_NIFTI_SUFFIX}",
        Path(output.mask_dir) / f"{pair.case_id}{DERIVED_NIFTI_SUFFIX}",
    )


def prepare_preprocess_output(
    pairs: list[CasePair], output: PreprocessOutput
) -> None:
    """在任何耗时计算前检查目录冲突，并创建独立派生目录。"""
    image_dir = Path(output.image_dir)
    mask_dir = Path(output.mask_dir)
    if image_dir.resolve() == mask_dir.resolve():
        raise ExtractionError(
            "E3013", "预处理的 image 与 mask 必须写入两个不同目录"
        )

    for pair in pairs:
        image_path, mask_path = preprocessed_output_paths(pair, output)
        if image_path.resolve() == pair.image_path.resolve():
            raise ExtractionError(
                "E3013",
                f"病例 {pair.case_id} 的预处理影像输出不能覆盖原始 image；"
                "请把 data.preprocess_dir 指向独立目录",
            )
        if mask_path.resolve() == pair.mask_path.resolve():
            raise ExtractionError(
                "E3013",
                f"病例 {pair.case_id} 的预处理 ROI 输出不能覆盖原始 mask；"
                "请把 data.preprocess_dir 指向独立目录",
            )
        if image_path.resolve() == mask_path.resolve():
            raise ExtractionError(
                "E3013", f"病例 {pair.case_id} 的派生 image/mask 输出路径冲突"
            )

    try:
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExtractionError(
            "E3013",
            "无法创建预处理输出目录，请检查 data.preprocess_dir、"
            f"父目录权限和磁盘空间（{exc.__class__.__name__}）",
        ) from exc


def _write_nifti_atomic(image: sitk.Image, target: Path) -> None:
    """先写同后缀临时文件，再替换目标，避免留下写了一半的派生影像。"""
    lower_name = target.name.lower()
    suffix = ".nii.gz" if lower_name.endswith(".nii.gz") else ".nii"
    temporary = target.with_name(f".{target.stem}.tmp{suffix}")
    try:
        sitk.WriteImage(
            image,
            str(temporary),
            useCompression=suffix == ".nii.gz",
        )
        temporary.replace(target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _verify_saved_geometry(
    saved: sitk.Image,
    expected: sitk.Image,
    case_id: str,
    kind: str,
    geometry_atol: float,
) -> None:
    """重读派生文件后核对尺寸与几何，防止压缩或 NIfTI 头写入造成错位。"""
    if saved.GetSize() != expected.GetSize():
        raise ExtractionError(
            "E3013", f"病例 {case_id} 保存后的 {kind} 尺寸与预处理结果不一致"
        )
    if not np.allclose(
        saved.GetOrigin(), expected.GetOrigin(), rtol=0.0, atol=geometry_atol
    ):
        raise ExtractionError(
            "E3013", f"病例 {case_id} 保存后的 {kind} origin 复核失败"
        )
    if not np.allclose(
        saved.GetSpacing(), expected.GetSpacing(), rtol=0.0, atol=geometry_atol
    ):
        raise ExtractionError(
            "E3013", f"病例 {case_id} 保存后的 {kind} spacing 复核失败"
        )
    if not np.allclose(
        saved.GetDirection(), expected.GetDirection(), rtol=0.0, atol=geometry_atol
    ):
        raise ExtractionError(
            "E3013", f"病例 {case_id} 保存后的 {kind} direction 复核失败"
        )


def save_preprocessed_case(
    image: sitk.Image,
    mask: sitk.Image,
    pair: CasePair,
    output: PreprocessOutput,
    geometry_atol: float,
) -> tuple[Path, Path]:
    """保存最终 image 与对应 mask，并重新读取核对。"""
    image_path, mask_path = preprocessed_output_paths(pair, output)
    try:
        image_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        _write_nifti_atomic(image, image_path)
        _write_nifti_atomic(mask, mask_path)
        saved_image = sitk.ReadImage(str(image_path))
        saved_mask = sitk.ReadImage(str(mask_path))
    except Exception as exc:  # noqa: BLE001 统一转为单例预处理失败
        raise ExtractionError(
            "E3013",
            f"病例 {pair.case_id} 保存或重读预处理 image/mask 失败"
            f"（{exc.__class__.__name__}）；请检查磁盘空间、目录权限和文件占用",
        ) from exc

    if saved_image.GetPixelID() != sitk.sitkFloat32:
        raise ExtractionError(
            "E3013", f"病例 {pair.case_id} 保存后的 image 不是 Float32"
        )
    if saved_mask.GetPixelID() != mask.GetPixelID():
        raise ExtractionError(
            "E3013", f"病例 {pair.case_id} 保存后的 mask 像素类型发生变化"
        )
    _verify_saved_geometry(saved_image, image, pair.case_id, "image", geometry_atol)
    _verify_saved_geometry(saved_mask, mask, pair.case_id, "mask", geometry_atol)
    return image_path, mask_path


def preprocess_case(
    pair: CasePair,
    labels: tuple[Label, ...],
    settings: PreprocessSettings,
    output: PreprocessOutput | None = None,
) -> tuple[sitk.Image, sitk.Image]:
    """执行已启用的预处理步骤；显式请求时保存最终成对结果。"""
    if len(labels) == 0:
        raise DataError("E1012", f"病例 {pair.case_id} 没有待提取的 ROI label")
    image = sitk.ReadImage(str(pair.image_path))
    mask = sitk.ReadImage(str(pair.mask_path))
    if (
        image.GetDimension() != mask.GetDimension()
        or image.GetDimension() not in (2, 3)
    ):
        raise ExtractionError(
            "E3013", f"病例 {pair.case_id} 的 image/mask 维度必须一致且为 2D 或 3D"
        )
    if (settings.n4 is not None or settings.spacing is not None) and (
        image.GetDimension() != 3 or mask.GetDimension() != 3
    ):
        raise ExtractionError(
            "E3013", f"病例 {pair.case_id} 的 N4/重采样步骤要求 image/mask 均为 3D"
        )

    steps = []
    if settings.n4 is not None:
        steps.append("N4")
    if settings.spacing is not None:
        steps.append("resample")
    if settings.normalization_method != "none":
        steps.append(f"normalize:{settings.normalization_method}")
    logger.info(
        "病例 %s 开始内存预处理：%s",
        pair.case_id,
        " -> ".join(steps) if steps else "仅统一影像像素类型",
    )

    if settings.n4 is not None:
        image = n4_correct(image, settings.n4, pair.case_id)
    resampled = False
    if settings.spacing is not None:
        image, mask = resample_full_image_and_mask(image, mask, settings, pair.case_id)
        resampled = True
    image = normalize_whole_image(
        image, pair.case_id, settings.normalization_method
    )
    logger.info("病例 %s 预处理完成，输出尺寸 %s", pair.case_id, image.GetSize())
    if resampled:
        _ensure_labels_after_resampling(mask, labels, pair.case_id)
    if output is not None:
        save_preprocessed_case(
            image,
            mask,
            pair,
            output,
            geometry_atol=settings.geometry_atol,
        )
        logger.info("病例 %s 的最终预处理 image/mask 已成对保存", pair.case_id)
    return image, mask
