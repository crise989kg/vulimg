# vulimg — 大语言模型生成代码的三通道图像化漏洞检测

- **代码仓库公开地址**：https://github.com/crise989kg/vulimg

本仓库是《计算机视觉课题实践》课程论文的配套代码与原始实验结果。
研究对象是**大语言模型生成的 C 代码**（大模型只作为代码生成方，不作为检测器）：
把代码渲染成 128×128 的三通道图像，用从头训练的轻量残差卷积网络（CodeImageNet，695,457 个参数）做“含漏洞 / 无漏洞”二分类。

## 一、代码出处与原创性声明（对应课程第 6 条要求）

- 本仓库中所有脚本（流式 JSON 解析、数据清洗抽样、三通道渲染、CNN 网络、训练与评估、TF-IDF 基线、Fisher 判别比与附加评估、绘图）均由本课题**自行编写**，**未复制、未导入、未调用任何已公开发表的漏洞检测或代码图像化开源实现**。
- 只使用通用基础库：PyTorch（张量计算/自动求导）、NumPy（数组）、scikit-learn（TF-IDF、LinearSVC、PCA/t-SNE、评价指标）、Matplotlib（论文绘图）、Pillow（预览图）、py7zr/multivolumefile（解压官方数据集压缩包）。
- 方法思路来源与借鉴边界：把代码转成图像做卷积分类的范式来自已有文献（如 VulCNN, ICSE 2022；TextCN-RGB, EAAI 2026），**“图像化”本身不是本文首创**；本文的工作是面向多模型 LLM 代码设计不依赖 Joern 等图分析工具的三通道词法/结构/风险编码，并在清洗去重后的 FormAI-v2 子集上做主对比、消融、特征可分性、排版鲁棒性与跨模型留出评估。文献引用详见论文参考文献。
- 数据集许可与引用：FormAI-v2 数据集来自官方 GitHub 仓库（MIT 许可），使用该数据请引用其官方论文（见下）。

## 二、数据集来源 URI（FormAI-v2）

- 官方仓库：https://github.com/FormAI-Dataset/FormAI-dataset （License: MIT）
- 本实验使用的标注文件（两分卷合计约 120 MB，解压为 `FormAI-v2.json` 约 2.9 GB）：
  - `https://raw.githubusercontent.com/FormAI-Dataset/FormAI-dataset/main/FormAI-v2-classification.7z.001`
  - `https://raw.githubusercontent.com/FormAI-Dataset/FormAI-dataset/main/FormAI-v2-classification.7z.002`
- 数据集官方引用论文：
  1. Tihanyi N, et al. *The FormAI Dataset: Generative AI in Software Security through the Lens of Formal Verification*. PROMISE 2023: 33–43. https://doi.org/10.1145/3617555.3617874
  2. Tihanyi N, et al. *How secure is AI-generated code: a large-scale comparison of large language models*. Empirical Software Engineering, 2025, 30: 47. https://doi.org/10.1007/s10664-024-10590-1

## 三、核心实验结果（全部来自真实运行，原始文件见 `results/`）

数据：原始 JSON 共扫描 883,140 条记录；只保留明确标签 `VULNERABLE`（正）与 `NON-VULNERABLE`（负），剔除 92,100 条 `UNKNOWN (time out)` 或 `PARSING ERROR` 记录；去除全部空白字符后按 SHA-1（前 12 位）全局去重（丢弃 572,653 条重复项），剩余 218,387 个独立源码候选；用 seed=0 蓄水池分别抽取正、负各 2,500 条（共 5,000 条，覆盖 9 个生成模型）。按样本 `id` 的 MD5 哈希确定性划分：训练 3,526、验证 752、测试 722（测试集正样本 371、负样本 351），同分布主实验各方法共用同一测试集。CNN 固定分类阈值 0.5，按验证集 AUC 选 20 轮中的最优权重，报告 3 个种子（0、1、2）的均值±样本标准差。

| 方法（对应 `summary.csv` 的 group） | 准确率 | 精确率 | 召回率 | F1 值 | ROC-AUC |
|---|---|---|---|---|---|
| `tfidf_svm`：TF-IDF(char_wb 1–3 gram)+LinearSVC | 0.9017 | 0.9190 | 0.8868 | **0.9026** | **0.9562** |
| `base_c1`：单通道 CNN（仅 C1） | 0.7442±0.0340 | 0.8121±0.0759 | 0.6757±0.1702 | 0.7225±0.0839 | 0.8365±0.0034 |
| `abl_c1c2`：C1+C2 | 0.7664±0.0187 | 0.8057±0.0047 | 0.7188±0.0502 | 0.7591±0.0275 | 0.8375±0.0161 |
| `abl_c1c3`：C1+C3 | 0.8403±0.0189 | 0.8336±0.0192 | 0.8616±0.0378 | **0.8470**（CNN 最高 F1） | 0.9076±0.0083 |
| `ours_c1c2c3`：三通道 CNN（本文） | 0.8107±0.0239 | 0.7881±0.0769 | 0.8814±0.0755 | 0.8275±0.0066 | 0.9046±0.0061 |

图像截断统计见 `data/images_stats.json`。每行按 128 个字符折行，累计超过 128 行时保留前 128 行。共 106/5,000 个程序被截断（2.12%），训练、验证和测试集分别为 76/3,526、17/752 和 13/722。可在抽样后执行 `python render.py --subset data/subset.jsonl --out data/images.npz` 重新生成统计，无需训练模型。

补充结果：
- **改进效果**：三通道 CNN 相对自研单通道 C1 基线 F1 提高 **10.50 个百分点**（相对 +14.53%），AUC 提高 **0.0681**，F1 种子间标准差缩小 **92.1%**。在相同网络上，给 C1 加入 C3 带来的平均 F1 增幅大于加入 C2。
- **双通道与三通道的权衡**：从 C1+C3 到 C1+C2+C3，平均召回率由 0.8616 升至 0.8814，平均精确率由 0.8336 降至 0.7881。每次测试有 371 个正例和 351 个负例，平均漏报从 51.3 减至 44.0，平均误报从 64.0 增至 92.7。平均 F1 降低 1.95 个百分点，F1 样本标准差从 0.0198 减至 0.0066。仅观察了 3 个训练种子，各次的召回率变化方向并不一致。
- **文本基线**：TF-IDF+LinearSVC 的 F1 为 0.9026，高于全部 CNN 配置。一种可能的解释是 C1 将普通标识符统一量化，字符 n-gram 仍能保留局部拼写信息。现有对比未单独控制这一因素。
- **排版扰动**（去注释、去空行后将指定花括号行并入上一行）：单通道 C1 的 F1 平均下降 **2.52** 个百分点，三通道平均下降 **1.55** 个百分点。按未舍入的逐种子数据计算，平均降幅相差 **0.96** 个百分点。TF-IDF 基本不变（见 `perturb_summary.csv` 与 `tfidf_extra.json`）。
- **特征可分性**：原始像素 Fisher 判别比约 0.008–0.011（`raw_fdr.json`）；种子 0 对应的 128 维池化特征 Fisher 判别比由单通道 0.4152 提升到三通道 0.7385（+77.8%，`feature_projection.json`）。
- **跨模型泛化**：仅用 `gpt35`+`falcon180b` 训练（训练 1,514 / 验证 322），在完全留出的 `gemma7b`（734 个样本）上 F1=0.6861、AUC=0.7937（`gen_holdout_gemma7b.json`）；低于同分布 `gemma7b` 测试子集的 0.8311（同时伴随训练样本量缩减，论文 5.5 节已做区分说明）。

## 四、论文数字与仓库文件对照表

| 论文位置 | 对应仓库文件 |
|---|---|
| 图 1 编码示例、图 2 总体架构 | `render.py`、`model.py`、`make_all_figs.py` |
| 图 3 混淆矩阵 | CNN 取各 `cnn_*.json` 的测试计数按种子平均，文本基线取 `tfidf_extra.json` 的 `raw_source`。行是真实类别，列是预测类别，百分比按行归一化。 |
| 图 4 主实验与消融 | 与表 3、表 4 共用测试指标 |
| 表 3（主实验） | `results/summary.csv`、`results/tfidf_svm.json`、`results/cnn_100_s*.json`、`results/cnn_111_s*.json` |
| 表 4（消融） | `results/cnn_110_s*.json`、`results/cnn_101_s*.json` 及上述文件 |
| 5.3 节特征可分性与图 5 | `results/raw_fdr.json`、`results/feature_projection.json` |
| 5.4 节排版扰动与图 6(a) | `results/perturb_summary.csv`、`results/tfidf_extra.json` |
| 5.5 节跨模型泛化、图 6(b) 与表 5 | `results/gen_holdout_gemma7b.json`、`results/tfidf_extra.json`、各 `cnn_*.json` 中的 `per_model_test` |
| 4.1–4.2 节数据清洗、来源及图像截断统计 | `data/images_stats.json`、`data/subset_stats.json` |
| 论文全部统计与矢量图 | `python make_all_figs.py figures`（直接读取仓库内 `results/` 和 `data/subset_stats.json` 生成 `paper_numbers.json` 与图，无需重跑训练） |

为兼容原有链接，`figures/` 下图 1 至图 6 的文件名依次为 `fig1_encoding_scheme`、`architecture`、`confusion_matrix`、`fig2_main_ablation`、`fig3_feature_projection`、`fig4_robust_generalization`。

## 五、目录与脚本说明

| 文件 | 作用 |
|---|---|
| `run_pipeline.sh` | 一键复现脚本：下载 → 解压 → 抽样 → 渲染 → 基线 → 全部训练 → 特征与附加评估 → 汇总 |
| `probe.sh` | 运行环境探测（显卡、内存、磁盘、PyTorch CUDA 可用性） |
| `fsutil.py` | 纯标准库流式 JSON 数组读取器（不把 2.9 GB 文件一次性载入内存） |
| `download_subset.py` | 标签白名单过滤、去空白哈希去重、蓄水池均衡抽样、生成模型名解析 |
| `datasplit.py` | 按样本 `id` 的 MD5 哈希确定性 7:1.5:1.5 划分（所有方法共用） |
| `render.py` | 三通道编码、超长折行与 128 行截断、扰动编码、图像缓存与预览 PNG |
| `model.py` | CodeImageNet 残差网络（`features()` 返回 128 维池化特征，`forward` 输出 logit） |
| `train.py` | 单配置训练/验证选优/测试评估/扰动集评估，输出逐模型分项指标 |
| `baseline_tfidf.py` | 字符 TF-IDF + LinearSVC 基线 |
| `run_experiments.py` | 批量运行主实验、消融、扰动评估与跨模型留出（支持 `--skip-existing` 断点续跑），写 `summary.csv` |
| `feature_analysis.py` | 从已保存权重提取池化特征并计算 Fisher 判别比（`--compute`），导出投影（`--export-projections`），或画特征图（`--plot`） |
| `extra_eval.py` | TF-IDF 归一化/扰动对照与分模型指标、原始像素空间 Fisher 判别比 |
| `make_all_figs.py` | 由仓库内 `results/*.json` 直接生成论文统计 `paper_numbers.json` 与黑白灰矢量图 |

## 六、复现命令

### A. 从随仓库发布的结果重画论文图

在仓库根目录运行。此模式仅需 Python 3.10+、NumPy、Matplotlib 和可供 Matplotlib 使用的中文字体（如 SimHei、Microsoft YaHei 或 Noto Sans CJK SC）。使用已有 JSON 和抽样统计，不下载数据，无需 GPU 和模型权重。

```bash
bash run_pipeline.sh --figures-only
```

没有 Bash 时可依次运行 `python run_experiments.py --summarize-only` 和 `python make_all_figs.py figures`。输出包括 `results/summary.csv`、`results/perturb_summary.csv`、`figures/paper_numbers.json` 和 6 张图。原始投影坐标保存在 `results/feature_projection.json`。

### B. 从数据重新训练

建议在独立副本中运行，避免覆盖随仓库发布的结果。完整流程需要 Linux、Bash、curl、Python 3.10+ 和与运行环境兼容的 PyTorch（建议使用带 CUDA 的环境）。提前为原始数据、图像和权重预留磁盘空间。

```bash
python -m pip install -r requirements.txt
bash run_pipeline.sh
bash run_pipeline.sh --figures-only
```

默认模式会重新下载和预处理数据，运行一次文本基线、4 种掩码各 3 个种子和 1 次跨模型留出实验，提取特征并汇总结果。即使仓库已有指标 JSON，默认流程也会重新训练。仅当重新提取了 `results/feat_100.npz` 与 `results/feat_111.npz` 时，才需要用 `python feature_analysis.py --export-projections results` 更新投影，完整流程已包含这一步。硬件和软件版本可能影响训练结果与 t-SNE 坐标。

### C. 中断后继续或检查脚本

```bash
bash run_pipeline.sh --resume
```

仅用于数据、代码和训练设置均未变更的同一工作目录。该模式仍执行下载和预处理，按完整训练任务续跑。CNN 指标与对应权重通过配置检查后才跳过该任务，缺少权重时会重新训练。未完成的任务从头开始。运行 `python test_reproduction.py` 可离线检查跳过逻辑、任务调度与特征投影，测试需要 PyTorch 和 scikit-learn。

## 七、实验运行环境

- 硬件：魔搭社区 Notebook GPU 实例（NVIDIA A10 23 GB 显存、8 核 CPU、32 GB 内存）；数据预处理、渲染与 TF-IDF 基线在免费 CPU 实例（8 核 32 GB）上完成，通过共享持久目录 `/mnt/workspace` 衔接。
- 软件：Ubuntu 22.04，Python 3.12，PyTorch 2.13.0（CUDA 13.0），scikit-learn、NumPy。单次 20 轮 CNN 训练在 A10 上约 35 秒，整套实验机时约 20 分钟；完成实验后实例已全部手动关闭。
- 大文件不入库：原始 JSON、`subset.jsonl`、图像 `.npz` 缓存与模型权重 `.pt` 均在 `.gitignore` 中忽略（可由上述脚本重新生成），仓库只提交代码、抽样统计、全部指标 JSON/CSV 与图。
