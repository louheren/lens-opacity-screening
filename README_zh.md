# 精简版使用说明

本目录保留运行代码、数据划分、必要参数和少量逐图预测结果，供训练、评估及复算指标使用。论文图片、表格副本、补充材料 Word/PDF 和重复核对报告已从这一版移除，完整整理版仍保留在本地。

**工作人员照片、Excel 索引和模型权重均未复制进来。对应目录已经建好。**

模型权重通过 [GitHub Releases 发布页面](https://github.com/louheren/lens-opacity-screening/releases)单独提供，下载和放置方法见下文。放射工作人员原始照片和完整 Excel 索引不在本仓库公开，原因及申请方式见“放射工作人员数据可用性”。

## 放射工作人员数据可用性

本仓库不公开放射工作人员的原始裂隙灯照片和完整 Excel 索引。这些材料包含或关联职业健康影像及个体信息，公开可能带来隐私泄露和重新识别风险。为保护参与者隐私，并遵守适用的伦理审查和机构数据管理要求，原始照片及完整索引不提供公开下载。研究者如需使用，须联系论文中列出的通讯作者提交数据访问申请，说明研究目的和拟开展的分析；申请须经审核并取得适用的伦理及机构授权后方可提供数据，必要时还须签署数据使用协议。提交申请不代表一定获批。仓库内保留的部分 CSV 含研究编号及对应的划分、分割状态或预测结果，不含原始照片和完整 Excel 索引。

## 放射工作人员数据放哪里

在 `data/worker/` 下放置这两项：

```text
data/worker/
  Photo_Index_Deidentified.xlsx
  Photos/
    P0001/
      I00001.jpg
    P0002/
      I00002.jpg
    ...
```

仅在获得数据访问批准后，才可在本地数据目录中使用已获准的照片。直接保留原有 `Photos` 文件夹内的人编号、照片名和子文件夹结构。原始数据为分割前 **231 人、936 张照片**；分割后的 912 张可用照片由程序处理产生。不得将受控访问的照片、完整索引或身份对应表重新上传到公开仓库。

Excel 使用 `Model_Index` 工作表；至少包含 `Participant_ID`、`Image_ID`、`Label`、`Relative_Path`。程序根据相对路径读取照片，不使用 `Absolute_Path`，公开副本可删除该列。**不要加入 `Source_Crosswalk_Restricted.xlsx` 身份对应表及整理备份。**

`data/worker/` 已经提供的几个 CSV 应保留，它们记录固定分组、标签、分割状态、交叉验证分折和选择的训练轮次，供程序读取和核对。

## 模型权重怎么下载、放哪里

打开 [GitHub Releases 发布页面](https://github.com/louheren/lens-opacity-screening/releases)，展开相应版本的 **Assets（附件）**，下载下面四个权重文件。保留原文件名，按表中位置放入本地项目目录：

| 文件 | 目标目录 | 用途 |
|---|---|---|
| `yolo_best.pt` | `weights/segmentation/` | 已训练好的瞳孔分割模型 |
| `moderate_last_stage_head_final.pth` | `weights/worker/` | 最终工作人员混浊筛查模型 |
| `EfficientNetB7_best.pth` | `weights/slid/` | SLID 训练的 B7；用于工作人员微调及未微调对照 |
| `moderate_head_only_final.pth` | `weights/worker/` | 仅分类头微调的对照模型 |

页面自动生成的 **Source code (zip)** 和 **Source code (tar.gz)** 是代码压缩包，不包含单独上传的权重附件。如果仓库设为私有，需登录具有仓库访问权限的 GitHub 账号才能获取附件。

工作人员的两个微调权重必须取自 **`run_20261122_123621`**。`weights/weight_manifest.csv` 列出了对应文件大小和 SHA-256，便于确认版本。

**只使用最终工作人员模型，先放前两项即可。** 重新开展工作人员微调还需要第三项；复现三种适配策略比较再加入第四项。

若需完整复现 SLID 五模型对比，还需在 `weights/slid/` 中另行提供 `SimpleCNN_best.pth`、`EfficientNetB0_best.pth`、`EfficientNetB4_best.pth` 和 `CvT_best.pth`。它们不属于上述四个核心权重。

`weights/initialization/` 只用于从初始模型重新训练，放置 `yolov8n-seg.pt` 和 `cvt_13_224/`。其中 `yolov8n-seg.pt` 是初始化权重，与训练完成后的 `yolo_best.pt` 不同。原始 CvT 初始化配置尚需补齐，不能据此宣称已可完整复现 CvT 的训练过程。

## 运行方式

以下命令均在本文件夹根目录执行。英文说明 `README.md` 提供了完整入口及参数说明。

不需要图片或权重，复算已保存预测的结果：

```bash
python -m pip install -r requirements-analysis.txt
python code/analysis/reproduce_results.py
```

需要复算置信区间时，在最后一条命令后加 `--bootstrap`。

提供图片、权重并安装 `requirements.txt` 后，直接评估最终工作人员模型：

```bash
python code/worker/evaluate_worker.py
```

这是加载训练好的权重，在固定内部留出集上重新分割、预测和计算指标，不会重新训练。其他两种模型使用 `--model head-only` 或 `--model unadapted`。

重新进行工作人员微调：

```bash
python code/worker/train_validate.py
```

程序读取固定分组和原始五折划分，进行微调及评估；新结果写入 `results/worker/`。原始设置为 batch 32、最多 50 轮、提前停止耐心值 10。不要单独运行辅助文件 `training_core.py`。

如果继续使用电脑上的原数据目录，无须重复复制：评估时用 `--data-root` 指向原目录；训练时同时提供 `--data-root` 和 `--index`。权重也支持指定外部文件路径。

SLID 原始照片放在 `data/slid/Original_Slit-lamp_Images/`，`Annotations.csv` 放在 `data/slid/`。`code/slid/train_slid.py` 为原始综合训练流程，校准曲线和 Grad-CAM 代码也已保留。默认输出到 `results/slid/`。

## 与论文保持一致的要点

- SLID 的 Youden 规则为 `p >= 0.22256998717784882`；工作人员使用 `p > 0.2226`，两者不能随意合并或改写。
- 工作人员结果对应最终运行的内部留出集复评，不能表述为独立外部验证。
- CvT、B4 的后期逐图预测与论文历史点估计各有一个样本的分类差异；本包复算的是保留的逐图预测版本，详情见英文 README。
- 依赖文件是运行所需软件列表，并非完整还原的历史环境。此次整理没有重新训练模型。

## GitHub 如何放

代码、README、小型 CSV 和必要配置作为仓库内容，模型权重通过 [GitHub Releases](https://github.com/louheren/lens-opacity-screening/releases)单独提供。下载权重附件后，按上面的目录结构放回本地即可。放射工作人员原始照片及完整 Excel 索引不公开，获取条件见“放射工作人员数据可用性”。

`.gitignore` 已排除权重、原始照片、Excel 和新生成的结果，因此把大文件放入本地目录后，不会通过普通 Git 提交自动上传。作者引用及代码许可仍需补充完善。
