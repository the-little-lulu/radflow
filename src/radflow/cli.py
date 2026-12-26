# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""radflow 命令行入口。

用法：
    python -m radflow.cli --config config.yaml check     校验配置
    python -m radflow.cli --config config.yaml convert --dicom-root <DICOM目录>
    python -m radflow.cli --config config.yaml extract   仅执行特征提取
    python -m radflow.cli --config config.yaml expand    生成瘤周环状 ROI
    python -m radflow.cli --config config.yaml split     临床关联与数据划分
    python -m radflow.cli --config config.yaml select    训练集内特征筛选
    python -m radflow.cli --config config.yaml icc       ICC(2,1) 一致性筛选
    python -m radflow.cli --config config.yaml train     八种模型训练与评估
    python -m radflow.cli --config config.yaml report    评估图形与基线表
    python -m radflow.cli --config config.yaml shap      手动 SHAP 分析
    python -m radflow.cli --config config.yaml compare    多签名指标与 DeLong 比较
    python -m radflow.cli --config config.yaml run       执行完整组学流程
    python -m radflow.cli --version

设计约定：业务参数一律来自 YAML，命令行只负责选择流程与配置文件。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from radflow import __version__
from radflow.core.config import load_config
from radflow.core.output_layout import ensure_output_layout, output_path
from radflow.core.errors import ConfigError, RadflowError
from radflow.core.logging_setup import configure_logging


def cmd_check(config_path: str) -> int:
    """执行预检：配置、路径、配对、几何、临床表，不做任何重计算。"""
    from radflow.core.checks import run_preflight

    cfg = load_config(config_path)
    project_name = cfg.raw.get("project", {}).get("name", "<未命名>")
    print(f"[INFO] 开始预检，项目: {project_name}")
    print("-" * 60)

    report = run_preflight(cfg)
    for msg in report.ok:
        print(f"[OK]   {msg}")
    for msg in report.warnings:
        print(f"[WARN] {msg}")
    for msg in report.errors:
        print(f"[FAIL] {msg}")

    print("-" * 60)
    if report.passed:
        tail = f"，{len(report.warnings)} 个提醒" if report.warnings else ""
        print(f"[RESULT] 预检通过{tail}，可以执行 extract")
        return 0
    print(f"[RESULT] 预检失败，{len(report.errors)} 个致命错误，请修正后重试")
    return 1


def cmd_convert(config_path: str, dicom_root: str) -> int:
    """把 DICOM 序列批量转换为 NIfTI，输出到 data.image_dir。"""
    from radflow.core.dicom import convert_dicom_batch

    cfg = load_config(config_path)
    configure_logging()
    ensure_output_layout(cfg, ("dicom",))
    image_dir = cfg.resolve(cfg.raw["data"]["image_dir"])
    work_dir = cfg.work_dir
    dicom_root_path = Path(dicom_root)

    results = convert_dicom_batch(
        dicom_root=dicom_root_path,
        output_dir=image_dir,
        anonymize=True,
    )
    print("-" * 60)
    ok = sum(1 for r in results if r.succeeded)
    for r in results:
        if r.succeeded:
            files = ", ".join(f.name for f in r.nifti_files)
            print(f"[OK]   {r.case_id} -> {files}")
        else:
            code = r.error_code or "E3008"
            print(f"[FAIL] {r.case_id} 转换失败 [{code}]：{r.stderr}")
    failed = len(results) - ok
    print("-" * 60)
    print(f"[RESULT] 转换完成 {ok}/{len(results)}，输出位置: data.image_dir")
    if failed:
        print(f"[FAIL] 共 {failed} 例转换失败；具体病例和原因已在上方逐条列出，修正后可单独重跑。")
    else:
        print("[OK]   全部病例转换成功")

    # 直接从源 DICOM 汇总扫描参数为一张 CSV（PII 硬排除），避免上千例散文件
    if ok > 0:
        from radflow.core.dicom_summary import write_dicom_summary

        summary_csv = output_path(cfg, "dicom", "dicom_manifest.csv")
        try:
            write_dicom_summary(dicom_root=dicom_root_path, output_csv=summary_csv)
            print("[OK]   扫描参数汇总表: dicom/dicom_manifest.csv")
        except RadflowError as exc:
            print(f"[WARN] 未生成扫描参数汇总表: {exc}")

    return 0 if failed == 0 else 1


def _print_extraction_result(result) -> None:
    """统一打印特征表与单例失败摘要。"""
    for table in result.tables:
        print(
            f"[OK]   label {table.label} 特征表: {table.path}"
            f"（{table.rows} 例 × {table.feature_count} 个特征）"
        )
    if result.value_issues:
        print(
            f"[FAIL] 特征完整性检查发现 {result.incomplete_case_count} 个病例、"
            f"{result.incomplete_task_count} 个病例-label 任务、"
            f"{result.missing_value_count} 个缺失或无效特征值"
        )
    elif result.tables:
        print("[OK]   已生成的特征表通过完整性检查：无空白、NaN、非数值或无穷值")

    if not result.failures:
        print("[RESULT] 特征提取全部成功")
        return

    print(f"[FAIL] 本次有 {len(result.failures)} 个病例-label 任务失败：")
    for failure in result.failures[:20]:
        print(
            f"       - {failure.case_id} label {failure.label} "
            f"[{failure.error_code}] {failure.reason}"
        )
    if len(result.failures) > 20:
        print(f"       ... 其余 {len(result.failures) - 20} 条见失败清单")
    print(f"[FAIL] 失败与无效特征值清单: {result.failure_csv}")
    print("[RESULT] 特征提取部分完成；存在失败病例，下游默认拒绝启动")


def cmd_expand(config_path: str) -> int:
    """逐例生成瘤周环状 mask；单例失败继续，最终返回失败状态。"""
    from radflow.radiomics.roi_expansion import run_roi_expansion

    cfg = load_config(config_path)
    result = run_roi_expansion(cfg)
    for case_id in result.succeeded:
        print(
            f"[OK]   {case_id}: 新增 label {result.ring_label} 环，"
            f"{result.ring_voxels[case_id]} 个体素"
        )
    for failure in result.failures:
        print(f"[FAIL] {failure.case_id} [{failure.code}] {failure.reason}")
    print(f"[OK]   派生 mask 目录: {result.output_dir}")
    print(
        f"[RESULT] ROI 扩张成功 {len(result.succeeded)} 例，"
        f"失败 {len(result.failures)} 例"
    )
    return 1 if result.failures else 0


def cmd_extract(
    config_path: str,
    mask_dir: str | None = None,
    feature_filename: str | None = None,
    feature_subdir: str | None = None,
) -> int:
    """执行逐 label 特征提取；存在单例失败时退出码为 1。"""
    from radflow.radiomics.pipeline import run_extraction

    cfg = load_config(config_path)
    configure_logging()
    ensure_output_layout(cfg, ("features",))
    result = run_extraction(
        cfg,
        mask_dir=mask_dir,
        feature_filename=feature_filename,
        feature_subdir=feature_subdir,
    )
    _print_extraction_result(result)
    return 1 if result.failures else 0

def cmd_split(config_path: str, allow_failed_cases: bool = False) -> int:
    """生成一轮或多轮 group_N.csv；各轮共享 ID/label 但重新抽样。"""
    from radflow.radiomics.data_split import run_split_batch

    cfg = load_config(config_path)
    configure_logging()
    results = run_split_batch(cfg, allow_failed_cases=allow_failed_cases)
    for warning in results[0].warnings:
        print(f"[WARN] {warning}")
    for result in results:
        print(
            f"[OK]   split_{result.split_index}（seed={result.seed}）: "
            f"{result.assignment_path}；训练 {result.train_count} 例，"
            f"验证 {result.valid_count} 例"
        )
        for table in result.modeling_tables:
            print(
                f"[OK]   label {table.label} 建模表: {table.path}"
                f"（{table.rows} 例 × {table.feature_count} 个特征）"
            )
    if results[0].cv_enabled:
        print(f"[OK]   训练集内 {results[0].cv_folds} 折已写入 fold 列；验证集 fold=0")
    print(f"[OK]   关联问题清单: {results[0].issues_path}")
    print(f"[RESULT] 已完成 {len(results)} 轮数据划分")
    return 0


def _print_validation_metrics(result) -> None:
    """在终端显示本轮验证集指标，完整数值仍以 CSV 为准。"""
    for row in result.metrics.loc[result.metrics["dataset"] == "valid"].itertuples(index=False):
        print(
            f"[OK]   {row.model} valid: AUC={row.auc:.4f} "
            f"(95%CI {row.auc_ci_lower:.4f}-{row.auc_ci_upper:.4f})，"
            f"Accuracy={row.accuracy:.4f}，Sensitivity={row.sensitivity:.4f}，"
            f"Specificity={row.specificity:.4f}，threshold={row.threshold:.8g}"
        )


def cmd_select(config_path: str, allow_failed_cases: bool = False) -> int:
    """逐轮执行筛选，并直接使用该轮入选特征训练全部已配置模型。"""
    from radflow.radiomics.data_split import discover_split_files
    from radflow.radiomics.failures import ensure_downstream_allowed
    from radflow.radiomics.modeling import (
        save_modeling_results,
        train_and_evaluate,
        write_metrics_summary,
    )
    from radflow.radiomics.select_features import (
        load_modeling_dataset,
        run_selection,
        save_selection,
        selection_step_enabled,
    )

    cfg = load_config(config_path)
    configure_logging()
    ensure_output_layout(cfg, ("selection",))
    previous_failures = ensure_downstream_allowed(cfg.work_dir, allow_failed_cases)
    if previous_failures and allow_failed_cases:
        print(f"[WARN] 已显式允许在 {len(previous_failures)} 条失败记录存在时继续")

    specs = discover_split_files(cfg)
    metric_paths = []
    failed_splits = []
    tag_splits = len(specs) > 1 or bool(specs[0].subdir)

    for spec in specs:
        label = f"split_{spec.index}" if spec.subdir else "single_split"
        try:
            dataset = load_modeling_dataset(cfg, clinical_path=spec.path)
            selection = run_selection(cfg, dataset, seed=spec.seed)
            features_path = save_selection(
                cfg, dataset, selection, subdir=spec.subdir
            )
            settings = cfg.raw["selection"]
            summary = [f"输入 {len(selection.input_features)} 个"]
            if not selection_step_enabled(settings, "zscore"):
                summary.append("z-score 已跳过")
            if selection_step_enabled(settings, "variance"):
                summary.append(f"低方差后 {len(selection.variance_retained)} 个")
            else:
                summary.append("低方差已跳过")
            if selection_step_enabled(settings, "pearson"):
                summary.append(f"Pearson 后 {len(selection.correlation_retained)} 个")
            else:
                summary.append("Pearson 已跳过")
            if selection_step_enabled(settings, "mrmr"):
                mrmr_target = int(settings.get("mrmr_n_features", 15))
                if len(selection.correlation_retained) < mrmr_target:
                    summary.append(
                        f"mRMR 后 {len(selection.mrmr_retained)} 个"
                        f"（候选不足 {mrmr_target}，全部保留）"
                    )
                else:
                    summary.append(f"mRMR 后 {len(selection.mrmr_retained)} 个")
            else:
                summary.append("mRMR 已跳过")
            if selection_step_enabled(settings, "lasso"):
                summary.append(f"LASSO 入选 {selection.selected_count} 个")
            else:
                summary.append(f"LASSO 已跳过，最终 {selection.selected_count} 个")
            print(f"[OK]   {label}: " + "；".join(summary))
            print(f"[OK]   {label} 特征矩阵: {features_path}")

            model_result = train_and_evaluate(
                cfg, dataset, selection, subdir=spec.subdir, seed=spec.seed
            )
            model_result.metrics["selected_features"] = ";".join(
                selection.selected_features
            )
            metrics_path, predictions_path = save_modeling_results(
                cfg,
                model_result,
                subdir=spec.subdir,
                split_index=spec.index if tag_splits else None,
                seed=spec.seed if tag_splits else None,
            )
            metric_paths.append(metrics_path)
            _print_validation_metrics(model_result)
            print(f"[OK]   {label} 指标: {metrics_path}")
            print(f"[OK]   {label} 预测: {predictions_path}")
        except RadflowError as exc:
            failed_splits.append(spec.index)
            print(f"[FAIL] {label}: {exc}")

    if bool(cfg.raw.get("split", {}).get("cv_enabled", False)) and not failed_splits:
        spec = specs[0]
        dataset = load_modeling_dataset(cfg, clinical_path=spec.path)
        if "fold" not in dataset.train.columns:
            raise RadflowError("E5001", "CV 已开启，但训练集缺少 fold 列")
        fold_numbers = sorted(int(value) for value in dataset.train["fold"].unique())
        for fold in fold_numbers:
            fold_train = dataset.train.loc[dataset.train["fold"] == fold].copy()
            counts = fold_train["label"].value_counts().to_dict()
            if len(fold_train) == 0 or set(counts) != {0, 1}:
                raise RadflowError(
                    "E5001",
                    f"第 {fold} 折训练数据必须同时包含阴性和阳性；当前计数: {counts}",
                )
            fold_dataset = type(dataset)(
                train=fold_train,
                valid=dataset.valid,
                feature_columns=dataset.feature_columns,
                excluded_feature_count=dataset.excluded_feature_count,
                cohort=dataset.cohort,
            )
            fold_result = run_selection(cfg, fold_dataset, seed=spec.seed + fold)
            fold_subdir = str(Path(spec.subdir) / "folds" / f"fold_{fold}")
            fold_path = save_selection(
                cfg, fold_dataset, fold_result, subdir=fold_subdir
            )
            print(
                f"[OK]   fold {fold}: 训练 {len(fold_train)} 例，"
                f"入选 {fold_result.selected_count} 个特征；矩阵 {fold_path}"
            )

    if metric_paths and tag_splits:
        all_path, summary_path, predictions_all_path = write_metrics_summary(cfg, metric_paths)
        print(f"[OK]   各轮指标汇总: {all_path}")
        print(f"[OK]   均值/标准差汇总: {summary_path}")
        print(f"[OK]   各轮病例预测汇总: {predictions_all_path}")

    if failed_splits:
        print(f"[RESULT] 完成 {len(metric_paths)}/{len(specs)} 轮；失败轮次: {failed_splits}")
        return 1
    if not metric_paths:
        return 1
    print("[RESULT] 逐轮特征筛选、八种模型训练与评估完成；验证集未参与筛选")
    return 0


def cmd_train(config_path: str, allow_failed_cases: bool = False) -> int:
    """读取各轮筛选 CSV 的特征列名，逐轮重新拟合 scaler 并训练模型。"""
    from radflow.radiomics.data_split import discover_split_files
    from radflow.radiomics.failures import ensure_downstream_allowed
    from radflow.radiomics.modeling import (
        save_modeling_results,
        train_and_evaluate,
        write_metrics_summary,
    )
    from radflow.radiomics.select_features import (
        load_modeling_dataset,
        load_selected_features,
    )

    cfg = load_config(config_path)
    configure_logging()
    ensure_output_layout(cfg, ("models", "metrics",))
    previous_failures = ensure_downstream_allowed(cfg.work_dir, allow_failed_cases)
    if previous_failures and allow_failed_cases:
        print(f"[WARN] 已显式允许在 {len(previous_failures)} 条失败记录存在时继续")

    specs = discover_split_files(cfg)
    metric_paths = []
    failed_splits = []
    tag_splits = len(specs) > 1 or bool(specs[0].subdir)

    for spec in specs:
        label = f"split_{spec.index}" if spec.subdir else "single_split"
        try:
            dataset = load_modeling_dataset(cfg, clinical_path=spec.path)
            selection = load_selected_features(cfg, dataset, subdir=spec.subdir)
            model_result = train_and_evaluate(
                cfg, dataset, selection, subdir=spec.subdir, seed=spec.seed
            )
            model_result.metrics["selected_features"] = ";".join(
                selection.selected_features
            )
            metrics_path, predictions_path = save_modeling_results(
                cfg,
                model_result,
                subdir=spec.subdir,
                split_index=spec.index if tag_splits else None,
                seed=spec.seed if tag_splits else None,
            )
            metric_paths.append(metrics_path)
            _print_validation_metrics(model_result)
            print(f"[OK]   {label} 模型目录: {cfg.work_dir / 'models' / spec.subdir}")
            print(f"[OK]   {label} 指标: {metrics_path}")
            print(f"[OK]   {label} 预测: {predictions_path}")
        except RadflowError as exc:
            failed_splits.append(spec.index)
            print(f"[FAIL] {label}: {exc}")

    if metric_paths and tag_splits:
        all_path, summary_path, predictions_all_path = write_metrics_summary(cfg, metric_paths)
        print(f"[OK]   各轮指标汇总: {all_path}")
        print(f"[OK]   均值/标准差汇总: {summary_path}")
        print(f"[OK]   各轮病例预测汇总: {predictions_all_path}")

    if failed_splits:
        print(f"[RESULT] 完成 {len(metric_paths)}/{len(specs)} 轮；失败轮次: {failed_splits}")
        return 1
    if not metric_paths:
        return 1
    print("[RESULT] 全部已配置模型逐轮训练与评估完成；验证集未参与拟合或阈值选择")
    return 0


def cmd_report(config_path: str, split: int | None = None) -> int:
    """生成评估图形、混淆矩阵计数表和含 P 值的临床基线表。"""
    from radflow.radiomics.report import (
        discover_report_targets,
        generate_evaluation_artifacts,
    )

    cfg = load_config(config_path)
    configure_logging()
    ensure_output_layout(cfg, ("figures",))
    targets = discover_report_targets(cfg, split=split)
    failed = []

    for subdir, metrics_path in targets:
        label = subdir or "single_split"
        try:
            predictions_path = metrics_path.parent / "case_predictions.csv"
            split_index = None
            if subdir.startswith("split_"):
                try:
                    split_index = int(subdir.removeprefix("split_"))
                except ValueError:
                    split_index = None
            artifacts = generate_evaluation_artifacts(
                cfg,
                metrics_path,
                predictions_path,
                subdir=subdir,
                split_index=split_index,
            )
            print(f"[OK]   {label}: {len(artifacts.figure_paths)} 张 PNG 图形")
            if artifacts.counts_path is not None:
                print(f"[OK]   {label} 混淆矩阵计数: {artifacts.counts_path}")
            if artifacts.baseline_path is not None:
                print(f"[OK]   {label} 基线表: {artifacts.baseline_path}")
            print(f"[OK]   {label} 图表目录: {artifacts.figures_dir}")
            for warning in artifacts.warnings:
                print(f"[WARN] {label}: {warning}")
        except RadflowError as exc:
            failed.append(label)
            print(f"[FAIL] {label}: {exc}")

    if failed:
        print(f"[RESULT] 报告图表完成 {len(targets) - len(failed)}/{len(targets)} 轮；失败: {failed}")
        return 1
    print("[RESULT] 评估图形与基线表生成完成")
    return 0


def cmd_shap(config_path: str, split: int | None = None) -> int:
    """在用户复核 AUC 并明确指定模型后，手动生成 SHAP 结果。"""
    from radflow.radiomics.data_split import discover_split_files
    from radflow.radiomics.shap_explain import run_shap_for_split

    cfg = load_config(config_path)
    configure_logging()
    ensure_output_layout(cfg, ("figures", "metrics",))
    settings = cfg.raw.get("shap", {})
    if not settings.get("enabled", False):
        print("[RESULT] shap.enabled=false；SHAP 不会随 AUC 自动执行，未生成结果")
        return 0

    specs = discover_split_files(cfg)
    if split is not None:
        if split < 1:
            print("[FAIL] --split 必须是 >=1 的整数")
            return 1
        specs = tuple(spec for spec in specs if spec.index == split)
        if not specs:
            print(f"[FAIL] 找不到 split_{split} 对应的 group_{split}.csv")
            return 1

    failed = []
    for spec in specs:
        label = f"split_{spec.index}" if spec.subdir else "single_split"
        try:
            artifacts = run_shap_for_split(cfg, spec.path, subdir=spec.subdir)
            counts = ", ".join(
                f"{subset}={count}" for subset, count in artifacts.sample_counts.items()
            )
            print(f"[OK]   {label}: 解释模型 {artifacts.model_name}；SHAP 样本数 {counts}")
            print(f"[OK]   {label}: {len(artifacts.figure_paths)} 张 PNG 图形")
            print(f"[OK]   {label}: {len(artifacts.value_paths)} 份病例 SHAP 值表")
            print(f"[OK]   {label}: {len(artifacts.importance_paths)} 份重要性表")
            if artifacts.waterfall_path is not None:
                print(f"[OK]   {label} Waterfall: {artifacts.waterfall_path}")
        except RadflowError as exc:
            failed.append(label)
            print(f"[FAIL] {label}: {exc}")

    if failed:
        print(f"[RESULT] SHAP 完成 {len(specs) - len(failed)}/{len(specs)} 轮；失败: {failed}")
        return 1
    print("[RESULT] SHAP 分析完成；训练集与验证集分别计算，未重新训练模型")
    return 0


def cmd_icc(
    config_path: str,
    reader1: str | None = None,
    reader2: str | None = None,
    main_features: str | None = None,
) -> int:
    """按同名特征表批量计算 ICC(2,1)，输出到 ICC_after 且文件名不变。"""
    from radflow.radiomics.icc import run_icc_batch

    cfg = load_config(config_path)
    configure_logging()
    ensure_output_layout(cfg, ("features",))
    threshold = float(cfg.raw["selection"].get("icc_threshold", 0.75))
    path_a = cfg.resolve(reader1) if reader1 else output_path(cfg, "features", "Read A")
    path_b = cfg.resolve(reader2) if reader2 else output_path(cfg, "features", "Read B")
    main_path = cfg.resolve(main_features) if main_features else None
    result = run_icc_batch(
        cfg,
        path_a,
        path_b,
        main_features=main_path,
        threshold=threshold,
    )
    for name, selected_path, alignment in result.outputs:
        print(
            f"[OK]   {name}: 共同 ID={alignment['n_common']}"
            f"（A={alignment['n_reader_a']}，B={alignment['n_reader_b']}，"
            f"A-only={alignment['reader_a_only']}，B-only={alignment['reader_b_only']}），"
            f"保留特征={alignment['n_selected']}"
        )
        print(f"       输出: {selected_path}")
    for name in result.unmatched_a:
        print(f"[WARN] Read A 中的 {name} 在 Read B 中没有同名文件，未计算 ICC")
    for name in result.unmatched_b:
        print(f"[WARN] Read B 中的 {name} 在 Read A 中没有同名文件，未计算 ICC")
    for name, error in result.failures:
        print(f"[FAIL] {name}: {error}")
    print(
        f"[RESULT] ICC 完成 {len(result.outputs)} 张表，失败 {len(result.failures)} 张；"
        f"阈值 ICC > {threshold}；输出文件名与 Read A/Read B 完全一致"
    )
    if result.outputs:
        print("[NEXT] 若计划继续建模，请将对应特征输入切换到 ICC_after 下的同名表")
    return 1 if result.failures else 0


def cmd_compare(config_path: str, split: int | None = None) -> int:
    """按 YAML 为每个签名指定算法，手动执行独立筛选与成对 DeLong 比较。"""
    from radflow.radiomics.model_comparison import run_comparison

    cfg = load_config(config_path)
    configure_logging()
    artifacts = run_comparison(cfg, split_index=split)
    print(f"[OK]   指标表（CSV）: {artifacts.metrics_csv}")
    print(f"[OK]   指标表（Excel）: {artifacts.metrics_xlsx}")
    print(f"[OK]   病例预测宽表: {artifacts.predictions_csv}")
    print(f"[OK]   成对 DeLong: {artifacts.delong_csv}")
    print(f"[OK]   IDI/NRI: {artifacts.idi_nri_csv}")
    for path in artifacts.figure_paths:
        print(f"[OK]   DeLong 热图: {path}")
    if artifacts.curve_paths:
        print(f"[OK]   ROC/校准/DCA 比较图目录: {artifacts.curve_paths[0].parent}")
    print("[RESULT] 签名比较完成；各签名独立筛选，训练集约登阈值用于对应验证集")
    return 0


def cmd_run(config_path: str, allow_failed_cases: bool = False) -> int:
    """执行一键流程；当前先经过提取，并在进入下游前执行失败闸门。"""
    from radflow.radiomics.failures import ensure_downstream_allowed
    from radflow.radiomics.pipeline import run_extraction

    cfg = load_config(config_path)
    configure_logging()
    ensure_output_layout(cfg, ("features",))

    previous_failures = ensure_downstream_allowed(cfg.work_dir, allow_failed_cases)
    if previous_failures and allow_failed_cases:
        print(f"[WARN] 已显式允许在 {len(previous_failures)} 条失败记录存在时继续")

    result = run_extraction(cfg)
    _print_extraction_result(result)
    current_failures = ensure_downstream_allowed(cfg.work_dir, allow_failed_cases)
    if current_failures and allow_failed_cases:
        print(f"[WARN] 已显式允许在 {len(current_failures)} 条失败记录存在时继续进入下游")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radflow",
        description="医学影像组学开源工作流（GPL-2.0-or-later，面向科研用途，不构成医疗器械或临床建议）",
    )
    parser.add_argument("--version", action="version", version=f"radflow {__version__}")
    parser.add_argument("--config", required=True, help="config.yaml 配置文件路径")
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", help="校验配置与数据")
    p_convert = sub.add_parser("convert", help="DICOM 序列目录转换为 NIfTI")
    p_convert.add_argument("--dicom-root", required=True,
                           help="DICOM 根目录，其下每个子目录视为一个病例")
    sub.add_parser("expand", help="在 i/j 平面生成肿瘤外围环状 ROI")
    p_extract = sub.add_parser("extract", help="执行影像组学特征提取")
    p_extract.add_argument("--mask-dir", default=None, help="临时覆盖 data.mask_dir，例如另一位医生的 ROI 目录")
    p_extract.add_argument("--feature-filename", default=None, help="输出 CSV 文件名；Read A/Read B 对同一分析表必须使用相同文件名，例如 DWI_3mm.csv")
    p_extract.add_argument("--feature-subdir", default=None, help="features 下的输出子目录；Read A/Read B 默认自动对应")
    p_split = sub.add_parser("split", help="临床关联、分层训练/验证划分与可选 CV")
    p_split.add_argument(
        "--allow-failed-cases",
        action="store_true",
        help="确认风险后，允许在剩余成功病例上继续执行划分",
    )
    p_select = sub.add_parser("select", help="逐轮完成特征筛选并直接训练模型")
    p_select.add_argument(
        "--allow-failed-cases", action="store_true",
        help="确认风险后，允许在剩余成功病例上继续",
    )
    p_icc = sub.add_parser("icc", help="按完全相同的文件名批量配对两位评价者的特征表并进行 ICC(2,1) 筛选")
    p_icc.add_argument(
        "--reader1",
        default=None,
        help="评价者 A 的 CSV 文件或目录；缺省为 output/features/Read A",
    )
    p_icc.add_argument(
        "--reader2",
        default=None,
        help="评价者 B 的 CSV 文件或目录；缺省为 output/features/Read B",
    )
    p_icc.add_argument(
        "--main-features",
        default=None,
        help="可选：完整主特征表 CSV 或目录；缺省使用 Read A，主表可保留更多病例",
    )
    p_train = sub.add_parser("train", help="复用最终特征矩阵训练模型并评估")
    p_train.add_argument(
        "--allow-failed-cases", action="store_true",
        help="确认风险后，允许在剩余成功病例上继续",
    )
    p_report = sub.add_parser("report", help="生成评估图形与临床基线表")
    p_report.add_argument(
        "--split",
        type=int,
        default=None,
        help="只生成指定重复划分轮次，例如 --split 1；缺省处理全部已有轮次",
    )
    p_shap = sub.add_parser("shap", help="按 YAML 指定模型手动生成 SHAP，不随训练自动执行")
    p_shap.add_argument(
        "--split",
        type=int,
        default=None,
        help="只分析指定重复划分轮次，例如 --split 1；缺省处理全部已有轮次",
    )
    p_compare = sub.add_parser(
        "compare", help="按 comparison.signatures 分别训练并比较多个特征签名"
    )
    p_compare.add_argument(
        "--split",
        type=int,
        default=None,
        help="指定重复划分轮次，例如 --split 1；缺省使用 comparison.split",
    )
    p_run = sub.add_parser("run", help="执行完整组学流程")
    p_run.add_argument(
        "--allow-failed-cases",
        action="store_true",
        help="确认风险后，允许在剩余成功病例上继续执行下游步骤",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check":
            return cmd_check(args.config)
        if args.command == "convert":
            return cmd_convert(args.config, args.dicom_root)
        if args.command == "expand":
            return cmd_expand(args.config)
        if args.command == "extract":
            return cmd_extract(args.config, args.mask_dir, args.feature_filename, args.feature_subdir)
        if args.command == "split":
            return cmd_split(args.config, args.allow_failed_cases)
        if args.command == "select":
            return cmd_select(args.config, args.allow_failed_cases)
        if args.command == "icc":
            return cmd_icc(
                args.config,
                args.reader1,
                args.reader2,
                args.main_features,
            )
        if args.command == "train":
            return cmd_train(args.config, args.allow_failed_cases)
        if args.command == "report":
            return cmd_report(args.config, args.split)
        if args.command == "shap":
            return cmd_shap(args.config, args.split)
        if args.command == "compare":
            return cmd_compare(args.config, args.split)
        if args.command == "run":
            return cmd_run(args.config, args.allow_failed_cases)
        return 2
    except ConfigError as exc:
        # 配置错误统一退出码 2，一次性列出全部问题（spec 第 2、21 条）
        print(f"[FAIL] {exc.code} 配置校验未通过：")
        for problem in exc.problems:
            print(f"       - {problem}")
        print("       请对照 config.example.yaml 修正后重新运行。")
        return 2
    except RadflowError as exc:
        # 数据/提取等运行期业务错误统一退出码 1；终端只显示中文摘要
        print(f"[FAIL] {exc}")
        print("       可按 docs/errors.md 的错误码与排查建议处理。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
