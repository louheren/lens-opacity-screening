# Lens opacity screening in radiation workers

Code accompanying **Deep learning for lens opacity screening in radiation workers using slit-lamp photographs**.
See [README_zh.md](README_zh.md) for Chinese setup instructions.

This compact package contains training/evaluation code, fixed sample partitions, essential configuration and anonymous prediction scores. Figures, manuscript tables, supplementary documents and duplicate audit reports remain with the paper/local archive.

## Contents

| Folder | Contents |
|---|---|
| `code/slid/` | Original SLID segmentation/classification pipeline, calibration and Grad-CAM |
| `code/worker/` | Worker adaptation, shared functions and evaluation using trained checkpoints |
| `code/analysis/` | Numerical reproduction from supplied predictions |
| `data/` | Fixed partitions, labels, original fold assignments and image-placement directories |
| `weights/` | Checkpoint-placement directories and exact filename/hash manifest |
| `predictions/` | One SLID five-model score file and five worker score files |
| `settings.json` | Seeds, thresholds and sample counts |

Raw radiation-worker photographs and the complete worker Excel index are not included in this repository. They contain or are linked to sensitive occupational-health images and participant information; public release could create privacy and re-identification risks. To protect participants and comply with applicable ethics and institutional data-governance requirements, these source data are not publicly available. Researchers seeking to use them must submit a data-access request to the corresponding author identified in the manuscript, describing the research purpose and proposed analyses. Access requires review and authorization under applicable ethics and institutional requirements; a data-use agreement may also be required. A request does not guarantee access. The repository includes selected analysis files with study IDs, such as partitions, segmentation status, and prediction results, but not the original photographs or complete index workbook. Model weights are provided separately through [GitHub Releases](https://github.com/louheren/lens-opacity-screening/releases). Original SLID data: https://github.com/xumingyu-hub/SLID . See `CITATION.md` and `LICENSE_NOTICE.md`.

## Data and trained weights

### Download model weights

Open [the model releases page](https://github.com/louheren/lens-opacity-screening/releases), expand **Assets** for the relevant release, and download the four checkpoint files listed below. Keep their filenames unchanged and place them in these directories relative to the repository root:

| File | Destination directory | Purpose |
|---|---|---|
| `yolo_best.pt` | `weights/segmentation/` | Trained pupil segmentation model |
| `moderate_last_stage_head_final.pth` | `weights/worker/` | Final radiation-worker classifier, with the last stage and classification head fine-tuned |
| `EfficientNetB7_best.pth` | `weights/slid/` | SLID-trained classifier, used for worker fine-tuning and the unadapted comparison |
| `moderate_head_only_final.pth` | `weights/worker/` | Worker classifier with only the classification head fine-tuned |

The automatically generated **Source code (zip)** and **Source code (tar.gz)** archives do not contain these separately attached weights. If the repository is private, access requires signing in with a GitHub account that has permission to view it.

`weights/weight_manifest.csv` records the expected filenames, sizes and SHA-256 hashes. The four checkpoints above cover the final worker model and its two classifier comparisons. Reproducing the full five-model SLID comparison additionally requires the optional checkpoints described in `weights/slid/README.md`.

### Local directory layout

```text
data/
  worker/
    Photo_Index_Deidentified.xlsx       # Model_Index worksheet
    Photos/P0001/I00001.jpg              # preserve the complete original tree
  slid/
    Annotations.csv
    Original_Slit-lamp_Images/...
weights/
  segmentation/yolo_best.pt
  slid/EfficientNetB7_best.pth
  worker/moderate_last_stage_head_final.pth
  worker/moderate_head_only_final.pth
```

Use worker checkpoints from **run_20261122_123621**. The final worker evaluation requires the trained segmenter and `moderate_last_stage_head_final.pth`. Worker retraining additionally requires the SLID B7 checkpoint. The head-only checkpoint is used for that comparison. Optional SLID comparison checkpoints and training initialization files are described in the corresponding weight folders.

If you have been authorized to access the worker source data, the data root contains 936 photographs from 231 participants before segmentation. `Photo_Index_Deidentified.xlsx` and `Photos/` must be siblings. The code resolves `Relative_Path`; it does not use `Absolute_Path`. Keep the original anonymous IDs and file hierarchy. Do not distribute the identity crosswalk or reorganization backups. See `data/worker/README.md` for column meanings and the access-request conditions.

## Run from the repository root

Numerical reproduction requires only the small bundled tables:

```bash
python -m pip install -r requirements-analysis.txt
python code/analysis/reproduce_results.py
# Optional: original bootstrap confidence intervals
python code/analysis/reproduce_results.py --bootstrap
```

For image processing and model training, install `requirements.txt` with the PyTorch build appropriate for your hardware. These files list dependencies; they are not a complete historical environment lock. The worker run recorded torch 2.6.0+cu124 and CUDA 12.4. Earlier SLID bootstrap metadata recorded Python 3.9.5; the manuscript reports Python 3.12.

Evaluate the final trained worker model after supplying its weights and data:

```bash
python code/worker/evaluate_worker.py
# Optional comparator
python code/worker/evaluate_worker.py --model head-only
python code/worker/evaluate_worker.py --model unadapted
```

The evaluation uses the supplied internal holdout and repeats pupil cropping, normalization and the fixed threshold. It does not fit a model. An existing external image directory can be used with `--data-root "/path/to/deidentified-data"`; checkpoints can be supplied with `--checkpoint` and `--yolo-weights`.

Retrain the two worker adaptation strategies using the saved split and folds:

```bash
python code/worker/train_validate.py
# To keep worker data in an existing external directory, specify both paths:
python code/worker/train_validate.py --data-root "/path/to/deidentified-data" --index "/path/to/deidentified-data/Photo_Index_Deidentified.xlsx"
```

Defaults: five saved participant-grouped folds, batch 32, maximum 50 epochs, patience 10. Final refit length is the median selected fold epoch; the original run selected 11 and 45 epochs. `training_core.py` is a helper, not a separate training entry point. Outputs go to a new `results/worker/run_*` directory.

SLID training and supplementary analyses:

```bash
python code/slid/train_slid.py
python code/slid/plot_reliability_b7.py
python code/slid/generate_efficientnetb7_manual_gradcam.py
```

`train_slid.py` is the original combined pipeline and starts training by default. It needs the original images, annotations, `weights/initialization/yolov8n-seg.pt` and the original CvT initialization folder. `SLID_ANALYSIS_ONLY=1` skips training and loads the released segmenter and five classifier checkpoints from `weights/`. It still requires the original images and annotations and generates crops. `SLID_BASE_DIR` changes the raw SLID data directory; `SLID_OUTPUT_DIR` changes the output directory, whose default is `results/slid/`. Calibration/Grad-CAM use released B7 weights and generated test crops; Grad-CAM accepts `--test-image-dir` for crops stored elsewhere. Retraining writes new weights to `results/`, without replacing released checkpoints in `weights/`.

The original CvT initialization/configuration snapshot still needs to be supplied; exact five-model retraining is not yet fully specified. Original SLID classifier training did not consistently seed all random-number generators. A new training run is not guaranteed to reproduce saved weights exactly.

## Evaluation conventions and provenance

- SLID Youden: **p >= 0.22256998717784882**. Worker comparison: **p > 0.2226**. Rounding or changing the SLID comparison operator changes one positive prediction.
- Worker results refer to the final run above: 687 usable development photographs and 225 usable holdout photographs. This is a same-source internal reassessment; all 58 holdout participants and 224/225 usable photographs overlapped a previously inspected analysis.
- The SLID saved CvT/B4 predictions each differ by one classification from historical Table 1 point estimates. Numerical reproduction reports this saved prediction snapshot; it does not silently replace the historical table. The original bootstrap intervals were derived from these saved predictions.
- The compact release relocates paths, extracts unchanged bootstrap functions and preserves the original worker validation-fold map. It also provides a checkpoint evaluation entry that reuses the original cropping/model/prediction functions. No retraining was performed while preparing the package.

Code and small tables are stored as repository files; trained model weights are distributed separately through [GitHub Releases](https://github.com/louheren/lens-opacity-screening/releases). Download the checkpoint attachments and place them in the folders above. The `.gitignore` intentionally excludes weights, raw photographs, workbooks and generated results from ordinary commits. Access conditions for the worker source photographs and full index are described above and in `data/worker/README.md`. Author citation and the selected code license still need to be finalized.
