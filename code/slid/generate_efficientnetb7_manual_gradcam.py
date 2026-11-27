"""Verify six manually selected test images and generate EfficientNet-B7 Grad-CAM figures.

This script reloads the saved EfficientNetB7_best.pth checkpoint. It does not
retrain or modify the model. Before making any figure, it verifies that the
specified images have the expected reference labels and are correctly
classified by the frozen model.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from torchvision import transforms

from generate_efficientnetb7_gradcam import (
    CLASS_NAMES,
    DEFAULT_BASE_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    GradCAM,
    build_model,
    cam_focus_score,
    configure_matplotlib,
    get_last_conv_layer,
    load_records,
    make_composite_figure,
    make_individual_case_figure,
    run_predictions,
    tensor_for_path,
)


# Replace only these IDs when selecting different representative examples.
# Class 0 = Normal; class 1 = Lens opacity.
MANUAL_CASE_IDS = {
    0: ("2", "92", "2492"),
    1: ("293", "2518", "317"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument("--test-image-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def resolve_device(requested: str):
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def sample_id(filename: str) -> str:
    return Path(filename).stem


def select_manual_records(all_records):
    records_by_id = {}
    for record in all_records:
        identifier = sample_id(record.filename)
        if identifier in records_by_id:
            raise RuntimeError(f"The test set contains duplicate image ID: {identifier}")
        records_by_id[identifier] = record

    selected_records = []
    for expected_class, identifiers in MANUAL_CASE_IDS.items():
        for identifier in identifiers:
            if identifier not in records_by_id:
                raise FileNotFoundError(
                    f"Manually selected image ID {identifier} was not found in the test CSV."
                )
            record = records_by_id[identifier]
            if record.label != expected_class:
                raise ValueError(
                    f"Image ID {identifier} has reference label {record.label} "
                    f"({CLASS_NAMES[record.label]}), but was assigned to {CLASS_NAMES[expected_class]}."
                )
            selected_records.append(record)
    return selected_records


def prepare_selected_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for expected_class, identifiers in MANUAL_CASE_IDS.items():
        for selection_rank, identifier in enumerate(identifiers, start=1):
            matches = predictions[predictions["filename"].map(sample_id) == identifier]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected one prediction record for image ID {identifier}, found {len(matches)}."
                )
            row = matches.iloc[0].to_dict()
            row.update(
                {
                    "manual_id": identifier,
                    "requested_class": expected_class,
                    "requested_label": CLASS_NAMES[expected_class],
                    "selection_rank": selection_rank,
                    "selected": True,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["true_class", "selection_rank"]).reset_index(drop=True)


def write_supporting_files(output_dir: Path, selected: pd.DataFrame) -> None:
    verification_columns = [
        "manual_id",
        "filename",
        "true_label",
        "predicted_label",
        "correct_prediction",
        "probability_normal",
        "probability_lens_opacity",
        "probability_true_class",
        "probability_margin",
        "cam_focus_score",
        "cam_top10_mass",
    ]
    verification = selected[verification_columns].copy()
    verification = verification.round(
        {
            "probability_normal": 4,
            "probability_lens_opacity": 4,
            "probability_true_class": 4,
            "probability_margin": 4,
            "cam_focus_score": 4,
            "cam_top10_mass": 4,
        }
    )
    verification.to_csv(output_dir / "manual_case_verification.csv", index=False, encoding="utf-8-sig")
    selected.to_csv(output_dir / "selected_cases.csv", index=False, encoding="utf-8-sig")

    legend = """Figure X. Class-specific Grad-CAM visualizations for EfficientNet-B7 in six manually preselected internal test images that were correctly classified by the frozen model. Three normal images (A-C) were visualized with the normal output as the target class (class 0), and three lens-opacity images (D-F) were visualized with the lens-opacity output as the target class (class 1). For each case, the input crop, class-specific Grad-CAM map, and heatmap overlay are shown from left to right. Prediction correctness and class probabilities for all displayed images are provided in the accompanying verification table. Yellow regions indicate relatively greater contribution to the target class score within each image. Each heatmap was independently normalized for spatial localization; color intensity should not be compared quantitatively across cases. These visualizations are qualitative and do not establish lesion-level localization, opacity subtype, or clinical etiology.
"""
    (output_dir / "figure_legend.txt").write_text(legend, encoding="utf-8")

    readme = """# Manual EfficientNet-B7 Grad-CAM analysis

This analysis reloads the frozen EfficientNetB7_best.pth checkpoint and verifies six manually preselected images from the existing internal test set. It does not retrain or modify the model.

The selected IDs are defined in MANUAL_CASE_IDS at the top of the analysis script. Figure production proceeds only when all selected images have their expected reference labels and are classified correctly. manual_case_verification.csv documents the reference label, predicted label, probability, and Grad-CAM focus metrics for each displayed image.

Grad-CAM maps are qualitative. They visualize image regions contributing to a selected class score; they do not prove lesion-level localization, identify an opacity subtype, or establish radiation causation. Maps are independently normalized and their color intensity is not quantitatively comparable between images.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = parse_args()
    base_dir = args.base_dir.resolve()
    checkpoint_path = args.checkpoint or base_dir / "weights" / "slid" / "EfficientNetB7_best.pth"
    test_csv = args.test_csv or base_dir / "data" / "slid" / "splits" / "test.csv"
    test_image_dir = args.test_image_dir or base_dir / "results" / "slid" / "cropped_pupils" / "test"
    output_dir = args.output_dir or base_dir / "results" / "gradcam_b7" / "manual_selected_results"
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

    all_records = load_records(test_csv, test_image_dir)
    selected_records = select_manual_records(all_records)
    model = build_model(device, checkpoint_path)
    predictions = run_predictions(model, selected_records, transform, device, args.batch_size)
    selected = prepare_selected_table(predictions)

    print(f"Using device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print("\nManual case verification:")
    print(
        selected[
            [
                "manual_id",
                "true_label",
                "predicted_label",
                "correct_prediction",
                "probability_lens_opacity",
            ]
        ].to_string(index=False)
    )

    label_verified = (selected["true_class"] == selected["requested_class"]).all()
    classification_verified = selected["correct_prediction"].all()
    if not label_verified or not classification_verified:
        selected["cam_focus_score"] = pd.NA
        selected["cam_top10_mass"] = pd.NA
        write_supporting_files(output_dir, selected)
        raise RuntimeError(
            "At least one manually selected image was not correctly classified. "
            f"Review {output_dir / 'manual_case_verification.csv'} and replace that image ID before generating a manuscript figure."
        )

    gradcam = GradCAM(model, get_last_conv_layer(model))
    cam_cache = {}
    try:
        for index, row in selected.iterrows():
            image_tensor = tensor_for_path(Path(row["path"]), transform, device)
            cam, _ = gradcam.generate(image_tensor, int(row["true_class"]))
            focus, top_mass = cam_focus_score(cam)
            selected.loc[index, "cam_focus_score"] = focus
            selected.loc[index, "cam_top10_mass"] = top_mass
            cam_cache[row["filename"]] = (cam, None)
    finally:
        gradcam.close()

    for _, row in selected.iterrows():
        stem = Path(row["filename"]).stem
        case_name = (
            f"case_{int(row['true_class'])}_{int(row['selection_rank'])}_{stem}_"
            f"p_opacity_{float(row['probability_lens_opacity']):.3f}.png"
        )
        make_individual_case_figure(row, cam_cache[row["filename"]][0], individual_dir / case_name)

    write_supporting_files(output_dir, selected)
    shutil.copy2(Path(__file__), output_dir / Path(__file__).name)
    composite_paths = make_composite_figure(
        selected,
        cam_cache,
        output_dir,
        filename_stem="Figure_GradCAM_EfficientNetB7_manual_selection",
    )

    print("\nAll six manually selected images were correctly classified.")
    print("Created manuscript exports:")
    for output_path in composite_paths:
        print(output_path)
    print(f"Verification table: {output_dir / 'manual_case_verification.csv'}")


if __name__ == "__main__":
    main()
