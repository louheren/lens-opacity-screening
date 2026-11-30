# Radiation-worker data

## Data availability and access

The raw radiation-worker slit-lamp photographs and complete Excel index are not publicly available. They contain or are linked to sensitive occupational-health images and participant information; public release could create privacy and re-identification risks. Researchers who wish to use these source data must submit a data-access request to the corresponding author identified in the manuscript, describing the research purpose and proposed analyses. Access is subject to review and authorization under applicable ethics and institutional data-governance requirements; a data-use agreement may also be required. Submitting a request does not guarantee access. Do not upload source photographs, the full workbook, identity crosswalk, or reorganization backups to a public repository.

Place Photo_Index_Deidentified.xlsx here (sheet: Model_Index), and the complete Photos/ tree alongside it.
Required index columns: Participant_ID, Image_ID, Label, Relative_Path. Eye may be retained.
Absolute_Path is not used; remove that machine-specific column from any public copy.
Do not include Source_Crosswalk_Restricted.xlsx or reorganization backups.

Included small files:
- dataset_manifest.csv: anonymous IDs, image-level label and relative path; required by the training helper.
- locked_split.csv: the fixed development/holdout assignment for all 936 photographs.
- segmentation_status.csv: the original 936-image segmentation outcomes; 912 succeeded.
- development_folds.csv: original validation-fold assignment for the 687 usable development images.
- cv_training.csv: original per-fold selected epochs/loss and validation metrics, needed to identify 11/45 refit epochs.

Label: negative or cataract. Numeric prediction labels: 0 = target-negative, 1 = lens opacity.
Relative_Path is relative to this data root, e.g. Photos/P0001/I00001.jpg.
Split = development or holdout. A participant belongs to one split and one validation fold.
原始照片和完整索引不公开，原因是其包含或关联敏感职业健康影像及个体信息，公开可能带来隐私泄露和重新识别风险。研究者如需使用，须联系论文中列出的通讯作者提交数据访问申请，说明研究目的和拟开展的分析。数据仅在申请审核通过，并取得适用的伦理及机构授权后提供；必要时还须签署数据使用协议。提交申请不代表一定获批。上述目录结构仅说明获批后的本地评估所需文件，不是公开下载地址。仓库保留了部分含研究编号的分析 CSV，但不含原始照片和完整 Excel 索引。不得将照片、完整索引、身份对应表或整理备份上传到公开仓库。
