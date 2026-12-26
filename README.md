# radflow · 医学影像组学开源工作流

> 面向 AI 编程助手（Codex / Cursor 等）设计的医学影像组学代码库。
> 无 GUI、无需安装为包：准备数据 → 用日常语言交代需求 → Codex 自动完成分析
> "影像与 ROI 准备（含可选瘤周扩张）→ 特征提取 → 筛选 → 建模 → 报告"全流程。

## 定位与边界

- **面向用户**：会使用 AI 编程助手的医学研究生与研究者
- **输入**：NIfTI 影像（DICOM 影像可先由 Codex 转换）+ 配对 NIfTI ROI（在 ITK-SNAP / 3D Slicer 勾画；肿瘤 ROI 可按需扩张为瘤周）+ 临床数据 CSV

## 使用提示

本项目面向医学影像组学研究，不构成医疗器械、诊断或治疗建议，也不构成额外的许可限制。
使用真实临床数据前，使用者应自行取得必要的伦理批准与知情同意，或确认符合适用的豁免条件，
并遵守个人信息保护、数据安全和医疗数据相关法律法规。

## 程序目录结构

```text
radflow/
├── LICENSE
├── NOTICE
├── README.md
├── research_plan_template.md
├── config.example.yaml  # 项目配置模板，由 Codex 使用，新手无需手动修改
├── requirements-build.txt  # pyradiomics 首次源码构建依赖
├── requirements.txt
├── params/
│   ├── pyradiomics_CT.yaml
│   ├── pyradiomics_MR.yaml
│   └── pyradiomics_US.yaml
├── scripts/
│   ├── check_nii_privacy.py
│   └── research_plan_form.py
└── src/radflow/
    ├── __init__.py
    ├── cli.py
    ├── core/
    └── radiomics/
```



## 数据与输出目录

运行前按实际数据准备以下目录；特征、筛选结果、模型、指标和图形默认写入 `output/`。

```text
radflow/
├── data/
│   ├── dicom/            # 可选：待转换的 DICOM 影像，每个病例一个子目录
│   ├── images/          # 原始影像
│   ├── masks/
│   │   ├── Read A/      # 主医生 ROI，与影像同名配对
│   │   └── Read B/      # 可选：第二位医生 ROI，与影像同名配对
│   ├── clinical.csv     # 临床或分组表；实际文件名和位置由 Codex 核对
│   ├── masks_pad_out/   # 可选：expand 生成的瘤周派生 mask
│   ├── split/           # split 生成的 group_N.csv
│   └── preprocess/
│       ├── image/       # 预处理后的影像
│       └── mask/        # 预处理后的 ROI
└── output/              # 运行产物；ICC 相关特征位于 features/Read A、features/Read B、features/ICC_after
```

各步骤只创建本次需要的输出区段，不生成无关的空 `dicom/`、`features/` 等目录；普通流程按 `features/`、`selection/`、`models/`、`metrics/`、`figures/` 等区段保存。多签名比较的结果统一写入 `output/comparison/split_N/`，包括指标表、病例预测、DeLong、IDI/NRI、ROC/校准/DCA 叠加图、热图和带签名前缀的模型；如果修改了 `project.work_dir`，`output/` 对应替换为该工作目录。IDI 使用连续预测概率；NRI 使用各签名自己的训练集 Youden 阈值进行分类。两者均按 `signature_1 - signature_2` 表示签名 1 相对签名 2 的变化，95% CI 和双侧 P 值采用正态近似。

## 快速开始

1. 准备 Python 环境。当前已验证 **64 位 Python 3.10/3.11**，推荐 Python 3.11；其他版本请先让 Codex 检查依赖兼容性。可以直接让 Codex 创建独立虚拟环境并安装依赖，无需手动操作；需要手动安装或排查构建问题时，参见下文“手动安装与构建失败排查”。
2. 按上文准备影像、ROI 和队列表，确保影像与 ROI 的 ID、文件名和几何信息一一对应。
3. 填写 `research_plan_template.md`，或直接用日常语言告诉 Codex 数据在哪里、要做什么、本次停在哪一步。项目设置、预检和运行操作都由 Codex 完成，无需手动修改配置文件或输入命令。

### 手动安装与构建失败排查（Windows）

如果需要手动安装，先确认本机可以使用 `py -3.11`，然后在项目根目录执行；使用 Python 3.10 时将 `py -3.11` 改为 `py -3.10`：

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.venv\Scripts\python.exe -m pip install pyradiomics==3.0.1 --no-build-isolation
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PyPI 上 pyradiomics 3.0.1 的官方 Windows wheel 只提供到 Python 3.7，因此 Python 3.10/3.11 会从源码构建。其 `setup.py` 会直接导入 NumPy，而 pip 默认的构建隔离环境不会预先安装 NumPy；所以需要先安装 `requirements-build.txt`，再使用 `--no-build-isolation`。Windows 还需安装 Visual Studio Build Tools 的“使用 C++ 的桌面开发”组件。安装完成后可用 `.venv\Scripts\python.exe -c "import radiomics; print(radiomics.__version__)"` 核验。

## 用科研计划驱动 Codex

如果不熟悉参数设置，可以让 Codex 启动本地问卷页面，用鼠标勾选和填写；内容会自动保存为 `research_plan.md`，无需导出，也不会覆盖空白模板。也可以直接复制 `research_plan_template.md` 手动填写，用日常语言写清研究问题、数据位置、ROI/预处理、划分与模型，以及多签名比较、SHAP、论文大纲等可选任务；高级参数保持默认值，有特殊需求再单独说明。

可以直接对 Codex 说：

> 请阅读我填写的科研计划，先检查缺失信息、矛盾和超出当前功能范围的要求；有不确定的地方先问我。确认后再修改配置并逐步执行，每一步汇报输出位置、失败病例和需要我确认的事项。不要自动选择最佳模型，也不要未经我再次确认运行 SHAP。

科研计划只描述研究意图，具体参数和运行操作由 Codex 处理。模板中的“不确定”不会被视为允许 Codex 自行假设。

完成分析并复核结果后，还可以让 Codex 依据科研计划和实际输出整理 `manuscript_outline.md`。大纲会区分已完成结果、待补信息和拟讨论内容，不虚构数值或文献；这是可选的文档辅助，不是 `radflow` 的自动命令，也不会自动生成完整论文正文。

## 参数模板选择

各参数含义见 `params/` 下 YAML 文件中的注释。预处理方法包括 N4 偏置校正、重采样，以及 z-score、[-1, 1]、[0, 255] 三种灰度归一化；是否执行由研究方案决定；重采样作用于完整影像，ROI 同步变换，问卷中的默认目标间距为 1 × 1 × 1 mm。三种归一化选择一种，常规衔接顺序为 N4 → 重采样 → 归一化。归一化使用整幅影像的全部体素计算，Codex 会把本次选择写入预处理参数。已在外部完成的处理请在科研计划中注明，以便同步调整特征提取参数，避免重复处理。切换归一化方式后，还需要重新核对灰度离散化的 `binWidth` 或 `binCount`。
最终影像和 ROI 会成对写入 `data/preprocess/image` 与 `data/preprocess/mask`；后续让 Codex 使用这两个目录，并说明数据已经完成预处理，即可跳过重复处理。CT 初始模板使用固定 binWidth=25 HU；US 初始模板面向单帧二维灰阶静态影像，采用 64 bins、Original、shape2D 与纹理特征。具体参数均可在 YAML 中查看和调整（一定要自行调整）。

### 可选：瘤周 ROI 扩张

瘤周扩张是独立步骤，不会随特征提取自动执行。默认把 label 1 在每个切片的 i/j 平面向外做 **2 像素方形膨胀**，不沿 z 轴扩展；原肿瘤仍为 label 1，新增瘤周环写为 label 2，输出到 `data/masks_pad_out`。这里的半径单位是体素。需要时直接让 Codex 执行瘤周扩张。

输出目录必须与当前影像、ROI 目录分开。若 ROI 已存在 label 2，或膨胀会覆盖其他 label，该例会报错且不覆盖原 ROI。确认输出后，让 Codex 继续使用当前影像和扩张后的 mask 提取特征，即可分别得到 label 1 和 label 2 的特征表。预处理后的数据应在最终影像和 ROI 上扩张；复用 `data/preprocess/image` 与 `data/preprocess/mask` 时，应说明数据已经完成预处理。

### 可选：ICC 一致性筛选

用于评估两位医生 ROI 提取特征的一致性，采用 ICC(2,1)，至少需要 2 个共同 ID；两表样本量可以不同，默认保留 ICC > 0.75 的特征。

ROI 放在 `data/masks/Read A` 和 `data/masks/Read B`，特征表分别放在 `output/features/Read A` 和 `output/features/Read B`。同一分析表在三处必须同名，例如两边的 `DWI.csv` 输出为 `ICC_after/DWI.csv`；多张表逐张处理，未配对文件会提示。

导出时保留主表全部病例，只留下 `ID` 和达标特征。继续建模时，将特征输入切换到 `ICC_after` 下的同名表，原始表不变。

## 版本路线

- **v0.1（进行中）**：组学全流程——可选 i/j 平面瘤周 ROI 扩张、多 label 分表提取、质控、可选 z-score/低方差/Pearson/mRMR/LASSO 筛选（默认全部开启，mRMR 默认最多保留 15 个）、八种模型与训练集内网格搜索、ROC/DCA/校准/基线表；SHAP 支持八种模型，代码已就绪，正式运行须在 AUC 复核后手动指定模型并执行；compare 支持多个特征签名分别指定算法、完整指标 Excel/CSV、成对 DeLong/IDI/NRI 比较以及 ROC/校准/DCA 叠加图

## 许可证

Copyright (C) 2026 YoluDeer contributors

本仓库以 **GPL-2.0-or-later** 发布：你可以依据 GNU General Public License 第 2 版，
或（由你选择）任何更新版本的条款使用、修改与再分发。SPDX 标识：`GPL-2.0-or-later`。
许可证全文见 LICENSE，衍生作品须同样以 GPL-2.0-or-later 开源。

第三方依赖许可证见 NOTICE。
