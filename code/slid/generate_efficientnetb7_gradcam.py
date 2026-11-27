"""Generate an audit-ready Grad-CAM comparison for EfficientNet-B7.

This script does not retrain or modify the original model. It reloads the
saved EfficientNetB7_best.pth checkpoint, evaluates the existing cropped
test set, and selects three correctly predicted images per class. Selection is
deterministic: correct predictions are pre-ranked by probability of the true
class, then the highest-confidence candidates are ranked using probability and
Grad-CAM spatial focus. The output figure uses class-specific targets:
normal=0 and lens opacity=1.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


DEFAULT_BASE_DIR = Path(__file__).resolve().parents[2]
CLASS_NAMES = {0: "Normal", 1: "Lens opacity"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224


@dataclass(frozen=True)
class TestRecord:
    filename: str
    label: int
    path: Path


class CroppedPupilDataset(Dataset):
    def __init__(self, records: list[TestRecord], transform: transforms.Compose):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.path).convert("RGB")
        return self.transform(image), record.label, record.filename


class GradCAM:
    """Minimal gradient-weighted class activation mapping implementation."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module: nn.Module, inputs, output: torch.Tensor) -> None:
        self.activations = output

    def _save_gradient(self, module: nn.Module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0]

    def generate(self, image: torch.Tensor, target_class: int) -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        probabilities = torch.softmax(logits, dim=1)
        logits[0, target_class].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activation gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().float().cpu().numpy()
        cam -= cam.min()
        max_value = float(cam.max())
        if max_value > 0:
            cam /= max_value
        return cam, probabilities[0].detach().cpu().numpy()

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument("--test-image-dir", type=Path, default=None)
    parser.add_argument("--n-per-class", type=int, default=3)
    parser.add_argument(
        "--candidate-pool",
        type=int,
        default=30,
        help="Maximum high-confidence correct cases per class evaluated by Grad-CAM.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.6,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def load_records(csv_path: Path, image_dir: Path) -> list[TestRecord]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {csv_path}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Cropped test-image directory not found: {image_dir}")

    records: list[TestRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = row["filename"].strip()
            label = int(row["label"])
            path = image_dir / filename
            if not path.exists():
                raise FileNotFoundError(
                    f"Cropped test image is missing: {path}. The CSV path column is not used."
                )
            records.append(TestRecord(filename=filename, label=label, path=path))
    if not records:
        raise RuntimeError("No test records were loaded.")
    return records


def build_model(device: torch.device, checkpoint_path: Path) -> nn.Module:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"EfficientNet-B7 checkpoint not found: {checkpoint_path}")

    model = models.efficientnet_b7(weights=None)
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=0.2, inplace=True), nn.Linear(num_features, 2))

    try:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


def get_last_conv_layer(model: nn.Module) -> nn.Module:
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Conv2d):
            return module
    raise RuntimeError("No Conv2d layer was found in EfficientNet-B7.")


def run_predictions(
    model: nn.Module,
    records: list[TestRecord],
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    dataset = CroppedPupilDataset(records, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    rows: list[dict] = []
    cursor = 0
    with torch.inference_mode():
        for images, labels, filenames in loader:
            probabilities = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
            predictions = probabilities.argmax(axis=1)
            for index, filename in enumerate(filenames):
                record = records[cursor + index]
                true_class = int(labels[index])
                pred_class = int(predictions[index])
                true_probability = float(probabilities[index, true_class])
                competing_probability = float(probabilities[index, 1 - true_class])
                rows.append(
                    {
                        "filename": filename,
                        "path": str(record.path),
                        "true_class": true_class,
                        "true_label": CLASS_NAMES[true_class],
                        "predicted_class": pred_class,
                        "predicted_label": CLASS_NAMES[pred_class],
                        "correct_prediction": bool(pred_class == true_class),
                        "probability_normal": float(probabilities[index, 0]),
                        "probability_lens_opacity": float(probabilities[index, 1]),
                        "probability_true_class": true_probability,
                        "probability_margin": true_probability - competing_probability,
                    }
                )
            cursor += len(filenames)
    return pd.DataFrame(rows)


def cam_focus_score(cam: np.ndarray) -> tuple[float, float]:
    """Return spatial focus (higher is sharper) and top-10% activation mass."""
    values = np.maximum(cam.ravel().astype(float), 0.0)
    total = float(values.sum())
    if total <= 0:
        return 0.0, 0.0
    probabilities = values / total
    entropy = -float(np.sum(probabilities * np.log(probabilities + 1e-12)))
    normalized_entropy = entropy / math.log(len(probabilities))
    focus = 1.0 - normalized_entropy
    n_top = max(1, int(math.ceil(0.10 * len(values))))
    top_mass = float(np.sort(probabilities)[-n_top:].sum())
    return focus, top_mass


def load_original(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.LANCZOS)) / 255.0


def tensor_for_path(path: Path, transform: transforms.Compose, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0).to(device)


def choose_cases(
    prediction_df: pd.DataFrame,
    n_per_class: int,
    candidate_pool: int,
    cam_generator: GradCAM,
    transform: transforms.Compose,
    device: torch.device,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, tuple[np.ndarray, np.ndarray]],
]:
    audit_rows: list[dict] = []
    cam_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for target_class in (0, 1):
        class_cases = prediction_df[
            (prediction_df["true_class"] == target_class) & prediction_df["correct_prediction"]
        ].copy()
        if len(class_cases) < n_per_class:
            raise RuntimeError(
                f"Only {len(class_cases)} correctly predicted {CLASS_NAMES[target_class]} cases were found; "
                f"{n_per_class} are required."
            )
        class_cases = class_cases.sort_values(
            ["probability_true_class", "probability_margin"], ascending=False
        ).head(min(candidate_pool, len(class_cases)))

        for _, row in class_cases.iterrows():
            path = Path(row["path"])
            image_tensor = tensor_for_path(path, transform, device)
            cam, probabilities = cam_generator.generate(image_tensor, target_class)
            focus, top_mass = cam_focus_score(cam)
            candidate = row.to_dict()
            candidate.update(
                {
                    "cam_target_class": target_class,
                    "cam_target_label": CLASS_NAMES[target_class],
                    "cam_focus_score": focus,
                    "cam_top10_mass": top_mass,
                    "selection_score": 0.80 * float(row["probability_true_class"]) + 0.20 * focus,
                }
            )
            audit_rows.append(candidate)
            cam_cache[row["filename"]] = (cam, probabilities)

    audit = pd.DataFrame(audit_rows)
    selected_parts: list[pd.DataFrame] = []
    for target_class in (0, 1):
        ranked = audit[audit["true_class"] == target_class].sort_values(
            ["selection_score", "probability_true_class", "cam_focus_score"], ascending=False
        ).copy()
        ranked["selection_rank"] = range(1, len(ranked) + 1)
        audit.loc[ranked.index, "selection_rank"] = ranked["selection_rank"]
        selected_parts.append(ranked.head(n_per_class))

    selected = pd.concat(selected_parts, ignore_index=True)
    selected["selected"] = True
    audit["selected"] = audit["filename"].isin(selected["filename"])
    selected = selected.sort_values(["true_class", "selection_rank"]).reset_index(drop=True)
    audit = audit.sort_values(["true_class", "selection_rank"]).reset_index(drop=True)
    selected_cache = {filename: cam_cache[filename] for filename in selected["filename"]}
    return audit, selected, selected_cache


def heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    return mpl.colormaps["magma"](cam)[..., :3]


def overlay_image(original: np.ndarray, cam: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    return np.clip((1.0 - alpha) * original + alpha * heatmap_rgb(cam), 0.0, 1.0)


def add_case_title(axis, row: pd.Series, panel_letter: str) -> None:
    opacity_probability = float(row["probability_lens_opacity"])
    axis.set_title(
        f"{panel_letter}  {row['true_label']} | P(opacity)={opacity_probability:.3f}\n"
        f"ID {Path(row['filename']).stem}",
        fontsize=5.8,
        fontweight="bold",
        loc="left",
        pad=2,
    )


def make_individual_case_figure(
    row: pd.Series,
    cam: np.ndarray,
    output_path: Path,
) -> None:
    original = load_original(Path(row["path"]))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), constrained_layout=True)
    panels = ((original, "Input"), (heatmap_rgb(cam), "Class-specific Grad-CAM"), (overlay_image(original, cam), "Overlay"))
    for axis, (image, title) in zip(axes, panels):
        axis.imshow(image)
        axis.set_title(title, fontsize=8, fontweight="bold")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.suptitle(
        f"{row['true_label']} | predicted {row['predicted_label']} | "
        f"P(lens opacity)={float(row['probability_lens_opacity']):.3f}",
        fontsize=9,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(output_path, dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def make_composite_figure(
    selected: pd.DataFrame,
    cam_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
    filename_stem: str = "Figure_GradCAM_EfficientNetB7_correct_predictions",
) -> list[Path]:
    """Build a double-column, six-case publication figure."""
    normal_cases = selected[selected["true_class"] == 0].sort_values("selection_rank")
    opacity_cases = selected[selected["true_class"] == 1].sort_values("selection_rank")
    case_rows = (normal_cases, opacity_cases)
    letters = iter("ABCDEF")

    fig = plt.figure(figsize=(7.2, 2.6))
    grid = fig.add_gridspec(
        nrows=2,
        ncols=9,
        left=0.06,
        right=0.995,
        bottom=0.12,
        top=0.86,
        wspace=0.045,
        hspace=0.24,
    )
    for row_index, cases in enumerate(case_rows):
        row_label = "Normal" if row_index == 0 else "Lens opacity"
        fig.text(0.06, 0.89 if row_index == 0 else 0.475, row_label, fontsize=7.4, fontweight="bold")
        for case_index, (_, case) in enumerate(cases.iterrows()):
            cam, _ = cam_cache[case["filename"]]
            original = load_original(Path(case["path"]))
            panel_images = (original, heatmap_rgb(cam), overlay_image(original, cam))
            letter = next(letters)
            for image_index, image in enumerate(panel_images):
                axis = fig.add_subplot(grid[row_index, case_index * 3 + image_index])
                axis.imshow(image)
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
                if image_index == 0:
                    axis.text(
                        0.035,
                        0.955,
                        letter,
                        transform=axis.transAxes,
                        ha="left",
                        va="top",
                        fontsize=7.5,
                        fontweight="bold",
                        color="black",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.55},
                    )

    fig.text(
        0.995,
        0.89,
        "Within each case: input | Grad-CAM | overlay",
        fontsize=5.7,
        color="#4A4A4A",
        ha="right",
    )

    fig.text(
        0.06,
        0.038,
        "Class-specific Grad-CAM maps are independently normalized within each image.",
        fontsize=5.3,
        color="#404040",
    )

    base = output_dir / filename_stem
    outputs = []
    for suffix, kwargs in (
        (".png", {"dpi": 600}),
        # Uncompressed TIFF avoids platform-specific LZW encoder failures.
        (".tiff", {"dpi": 600}),
        (".pdf", {}),
        (".svg", {}),
    ):
        path = base.with_suffix(suffix)
        fig.savefig(path, bbox_inches=None, **kwargs)
        outputs.append(path)
    plt.close(fig)
    return outputs


def save_selection_files(
    prediction_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    prediction_df.to_csv(output_dir / "test_set_predictions.csv", index=False, encoding="utf-8-sig")
    audit_df.to_csv(output_dir / "selection_audit.csv", index=False, encoding="utf-8-sig")
    selected_df.to_csv(output_dir / "selected_cases.csv", index=False, encoding="utf-8-sig")


def write_supporting_text(output_dir: Path, selected_df: pd.DataFrame) -> None:
    selected_table = selected_df[
        [
            "selection_rank",
            "filename",
            "true_label",
            "predicted_label",
            "probability_normal",
            "probability_lens_opacity",
            "probability_true_class",
            "probability_margin",
            "cam_focus_score",
            "cam_top10_mass",
        ]
    ].copy()
    selected_table = selected_table.round(
        {
            "probability_normal": 4,
            "probability_lens_opacity": 4,
            "probability_true_class": 4,
            "probability_margin": 4,
            "cam_focus_score": 4,
            "cam_top10_mass": 4,
        }
    )
    table_text = selected_table.to_csv(index=False)
    (output_dir / "selected_cases_summary.csv").write_text(table_text, encoding="utf-8")

    legend = """Figure X. Class-specific Grad-CAM visualizations for EfficientNet-B7 in six correctly classified internal test images. Three normal images (A-C) were visualized with the normal output as the target class (class 0), and three lens-opacity images (D-F) were visualized with the lens-opacity output as the target class (class 1). For each case, the input crop, class-specific Grad-CAM map, and heatmap overlay are shown from left to right. Cases were selected from correct test-set predictions using a prespecified confidence-and-spatial-focus ranking. Yellow regions indicate relatively greater contribution to the target class score within each image. Each heatmap was independently normalized for spatial localization; color intensity should not be compared quantitatively across cases. These visualizations are qualitative and do not establish lesion-level localization, opacity subtype, or clinical etiology.
"""
    (output_dir / "figure_legend.txt").write_text(legend, encoding="utf-8")

    readme = """# EfficientNet-B7 Grad-CAM analysis

## Purpose

This analysis reloads the frozen `EfficientNetB7_best.pth` checkpoint and creates a class-specific Grad-CAM comparison for three correctly predicted normal images and three correctly predicted lens-opacity images from the existing internal test set. It does not retrain or modify the model.

## Selection rule

1. Retain only test images for which the predicted class equals the reference label.
2. Within each class, rank candidates by probability assigned to the true class and retain the highest-confidence candidate pool.
3. Calculate class-specific Grad-CAM for that pool: class 0 for normal images and class 1 for lens-opacity images.
4. Rank the pool with `0.80 * true-class probability + 0.20 * Grad-CAM focus score` and retain the top three cases in each class.

`selection_audit.csv` records every candidate considered, including prediction probabilities, probability margins, focus score, top-10% activation mass, rank, and final selection status.

## Interpretation boundary

Grad-CAM visualizes image regions contributing to a selected class score. It does not prove lesion-level localization, identify an opacity subtype, establish radiation causation, or demonstrate that colour intensity is comparable across images. Heatmaps are independently normalized to describe spatial distribution.

## Main outputs

- `Figure_GradCAM_EfficientNetB7_correct_predictions.png`: manuscript preview.
- `Figure_GradCAM_EfficientNetB7_correct_predictions.tiff`: 600 dpi manuscript raster export.
- `Figure_GradCAM_EfficientNetB7_correct_predictions.pdf` and `.svg`: editable-text publication exports.
- `individual_cases/`: one three-panel Grad-CAM figure per selected image.
- `selected_cases.csv` and `selection_audit.csv`: selection traceability.
- `figure_legend.txt`: manuscript-ready English figure legend.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def copy_script(script_path: Path, output_dir: Path) -> None:
    destination = output_dir / script_path.name
    if script_path.resolve() != destination.resolve():
        shutil.copy2(script_path, destination)


def main() -> None:
    args = parse_args()
    if args.n_per_class < 1:
        raise ValueError("--n-per-class must be at least 1.")
    if args.candidate_pool < args.n_per_class:
        raise ValueError("--candidate-pool must be at least --n-per-class.")

    base_dir = args.base_dir.resolve()
    checkpoint_path = args.checkpoint or base_dir / "weights" / "slid" / "EfficientNetB7_best.pth"
    test_csv = args.test_csv or base_dir / "data" / "slid" / "splits" / "test.csv"
    test_image_dir = args.test_image_dir or base_dir / "results" / "slid" / "cropped_pupils" / "test"
    output_dir = args.output_dir or base_dir / "results" / "gradcam_b7" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    individual_dir = output_dir / "individual_cases"
    individual_dir.mkdir(exist_ok=True)

    configure_matplotlib()
    device = resolve_device(args.device)
    transform = transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    records = load_records(test_csv, test_image_dir)
    model = build_model(device, checkpoint_path)
    target_layer = get_last_conv_layer(model)
    print(f"Using device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Test records: {len(records)}")
    print(f"Grad-CAM target layer: {target_layer}")

    predictions = run_predictions(model, records, transform, device, args.batch_size)
    correct_total = int(predictions["correct_prediction"].sum())
    print(f"Correct test predictions: {correct_total}/{len(predictions)}")

    gradcam = GradCAM(model, target_layer)
    try:
        audit, selected, cam_cache = choose_cases(
            predictions,
            args.n_per_class,
            args.candidate_pool,
            gradcam,
            transform,
            device,
        )
    finally:
        gradcam.close()

    for _, row in selected.iterrows():
        stem = Path(row["filename"]).stem
        case_name = (
            f"case_{int(row['true_class'])}_{int(row['selection_rank'])}_{stem}_"
            f"p_opacity_{float(row['probability_lens_opacity']):.3f}.png"
        )
        make_individual_case_figure(row, cam_cache[row["filename"]][0], individual_dir / case_name)

    composite_paths = make_composite_figure(selected, cam_cache, output_dir)
    save_selection_files(predictions, audit, selected, output_dir)
    write_supporting_text(output_dir, selected)
    copy_script(Path(__file__), output_dir)

    print("\nSelected cases:")
    print(
        selected[
            ["true_label", "selection_rank", "filename", "probability_lens_opacity", "cam_focus_score"]
        ].to_string(index=False)
    )
    print("\nCreated manuscript exports:")
    for output_path in composite_paths:
        print(output_path)
    print(f"\nAll outputs: {output_dir}")


if __name__ == "__main__":
    main()
