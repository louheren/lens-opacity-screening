#!/usr/bin/env python
"""Train and evaluate the three prespecified EfficientNet-B7 strategies."""
import argparse
import json
import logging
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

import training_core as base


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=base.EXPERIMENT_DIR)
    p.add_argument("--results-root", type=Path, default=base.REPO_ROOT / "results" / "worker")
    p.add_argument("--run-name", default=None)
    p.add_argument("--data-root", type=Path, default=base.DEFAULT_ROOT)
    p.add_argument("--index", type=Path, default=base.DEFAULT_INDEX)
    p.add_argument("--b7-weights", type=Path, default=base.DEFAULT_B7)
    p.add_argument("--yolo-weights", type=Path, default=base.DEFAULT_YOLO)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    holdout = p.add_mutually_exclusive_group()
    holdout.add_argument("--evaluate-holdout", dest="evaluate_holdout", action="store_true",
                         help="Evaluate the locked internal holdout (default)")
    holdout.add_argument("--development-only", dest="evaluate_holdout", action="store_false",
                         help="Skip holdout evaluation")
    p.set_defaults(evaluate_holdout=True)
    p.add_argument("--bootstrap-reps", type=int, default=2000)
    return p.parse_args()


def make_run_dir(args):
    name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("--run-name must be a simple directory name")
    path = args.results_root.resolve() / name
    path.mkdir(parents=True, exist_ok=False)
    for sub in ("tables", "predictions", "images", "weights", "error_samples"):
        (path / sub).mkdir()
    return path


def plots(pred, title, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = pred.label.to_numpy(dtype=int)
    prob = pred.prob_cataract.to_numpy(dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("ROC and calibration require both classes")
    fpr, tpr, thresholds = roc_curve(y, prob, drop_intermediate=False)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, prob):.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set(xlabel="False positive rate", ylabel="Sensitivity", title=title + " ROC")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(str(prefix) + "_roc.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots()
    for label, name in ((0, "Negative"), (1, "Cataract")):
        ax.hist(prob[y == label], bins=np.linspace(0, 1, 11), alpha=0.55, label=name)
    ax.axvline(base.THRESHOLD, color="black", linestyle="--", label=f"Fixed = {base.THRESHOLD}")
    ax.set(xlabel="Predicted score", ylabel="Number of images", title=title + " score distribution")
    ax.legend(); fig.tight_layout(); fig.savefig(str(prefix) + "_distribution.png", dpi=200); plt.close(fig)

    bin_ids = np.minimum((prob * 10).astype(int), 9)
    rows = []
    for i in range(10):
        mask = bin_ids == i
        if mask.any():
            rows.append({"bin": i, "count": int(mask.sum()), "positive_count": int(y[mask].sum()),
                         "mean_probability": float(prob[mask].mean()), "positive_fraction": float(y[mask].mean())})
    bins = pd.DataFrame(rows)
    bins.to_csv(str(prefix) + "_calibration_bins.csv", index=False)
    fraction, mean = calibration_curve(y, prob, n_bins=10, strategy="uniform")
    fig, ax = plt.subplots()
    ax.plot(mean, fraction, "o-", label="Observed")
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    for _, row in bins.iterrows():
        ax.annotate(f"n={int(row['count'])}", (row.mean_probability, row.positive_fraction), fontsize=7)
    ax.set(xlabel="Mean predicted score", ylabel="Observed positive fraction", title=title + " calibration")
    ax.legend(); fig.tight_layout(); fig.savefig(str(prefix) + "_calibration.png", dpi=200); plt.close(fig)

    cm = confusion_matrix(y, prob > base.THRESHOLD, labels=[0, 1])
    fig, ax = plt.subplots(); im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Negative", "Cataract"],
           yticklabels=["Negative", "Cataract"], xlabel="Predicted", ylabel="Actual", title=title + " confusion")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(str(prefix) + "_confusion.png", dpi=200); plt.close(fig)
    return fpr, tpr, thresholds


def export_errors(pred, frame, out, name):
    metadata = frame[["Image_ID", "Label", "Split", "Resolved_Path", "Crop_Path"]].rename(
        columns={"Label": "true_label", "Split": "split"})
    combined = pred.merge(metadata, on="Image_ID", validate="one_to_one")
    combined["predicted_label"] = np.where(
        combined.prob_cataract > base.THRESHOLD, "cataract", "negative")
    combined["error_type"] = np.select(
        [(combined.predicted_label == "cataract") & (combined.true_label == "negative"),
         (combined.predicted_label == "negative") & (combined.true_label == "cataract")],
        ["false_positive", "false_negative"], default="correct")
    errors = combined[combined.error_type != "correct"].copy()
    columns = ["error_type", "split", "Participant_ID", "Image_ID", "true_label",
               "predicted_label", "prob_cataract", "threshold", "Resolved_Path", "Crop_Path"]
    errors["threshold"] = base.THRESHOLD
    errors[columns].to_csv(out / "tables" / (name + "_classification_errors.csv"),
                           index=False, encoding="utf-8-sig")
    for row in errors.itertuples(index=False):
        kind = row.error_type
        for source_text, variant in ((row.Resolved_Path, "original"), (row.Crop_Path, "crop")):
            source = Path(source_text)
            if source.is_file():
                target = out / "error_samples" / name / kind / variant
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target / (str(row.Image_ID) + source.suffix))


def youden_result(pred, method):
    y = pred.label.to_numpy(dtype=int)
    prob = pred.prob_cataract.to_numpy(dtype=float)
    if len(np.unique(y)) != 2:
        return None
    fpr, tpr, thresholds = roc_curve(y, prob, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    candidates = np.flatnonzero(finite)
    index = candidates[np.argmax((tpr - fpr)[finite])]
    return {"method": method, "threshold": float(thresholds[index]),
            "sensitivity": float(tpr[index]), "specificity": float(1 - fpr[index]),
            "auc": float(roc_auc_score(y, prob))}


def comparison_row(experiment_version, augmentation, strategy, evaluation,
                   metrics, epochs, patience, youden=None, note="", selected_epoch=None,
                   worker_ci=None):
    """Flatten one result into the common comparison table schema."""
    row = {
        "experiment_version": experiment_version,
        "augmentation": augmentation,
        "strategy": strategy,
        "evaluation": evaluation,
        "epochs": epochs,
        "patience": patience,
        "selected_epoch": selected_epoch,
        "threshold": metrics.get("threshold", base.THRESHOLD),
        "n_images": metrics.get("n_images"),
        "n_workers": metrics.get("n_workers"),
        "auc": metrics.get("auc"),
        "sensitivity": metrics.get("sensitivity"),
        "specificity": metrics.get("specificity"),
        "balanced_accuracy": metrics.get("balanced_accuracy"),
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "f1": metrics.get("f1"),
        "tn": metrics.get("tn"),
        "fp": metrics.get("fp"),
        "fn": metrics.get("fn"),
        "tp": metrics.get("tp"),
        "youden_threshold": youden.get("threshold") if youden else None,
        "youden_sensitivity": youden.get("sensitivity") if youden else None,
        "youden_specificity": youden.get("specificity") if youden else None,
        "note": note,
    }
    for metric in ("sensitivity", "specificity", "balanced_accuracy", "accuracy", "auc"):
        interval = (worker_ci or {}).get(metric)
        row[f"{metric}_ci_low"] = interval[0] if interval else None
        row[f"{metric}_ci_high"] = interval[1] if interval else None
    return row


def fit_final(dev, strategy, epochs, args, device):
    model = base.build_model(args.b7_weights, device, strategy)
    loader, _ = base.make_loaders(dev, dev.iloc[:0].copy(), args, device)
    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("classifier")]
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("classifier")]
    groups = [{"params": head, "lr": 1e-4}] + ([{"params": body, "lr": 1e-5}] if body else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward(); opt.step()
    return model


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda:0" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    args.device_resolved = device
    args.output_dir = args.input_dir.resolve()
    args.save_fold_predictions = True
    for path in (args.index, args.b7_weights, args.yolo_weights,
                 args.output_dir / "dataset_manifest.csv", args.output_dir / "locked_split.csv"):
        if not path.is_file():
            raise FileNotFoundError(path)
    df = base.load_manifest(args)
    locked = pd.read_csv(args.output_dir / "locked_split.csv", dtype=str).fillna("")
    keys = ["Image_ID", "Participant_ID", "Label", "Relative_Path"]
    if locked.Image_ID.duplicated().any() or len(locked) != len(df):
        raise ValueError("Locked split has duplicate or missing images")
    comparison = df[keys].merge(locked[keys + ["Split"]], on=keys, how="outer", indicator=True, validate="one_to_one")
    if not comparison._merge.eq("both").all() or not comparison.Split.isin(["development", "holdout"]).all():
        raise ValueError("Locked split does not match image IDs, people, labels or paths in manifest")
    if comparison.groupby("Participant_ID").Split.nunique().max() != 1:
        raise ValueError("A participant occurs in both split groups")
    df["Split"] = df.Image_ID.map(locked.set_index("Image_ID").Split)
    out = make_run_dir(args)
    base.setup_logging(out)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    logging.info("Device=%s; CUDA available=%s; CUDA version=%s; GPU=%s",
                 device, torch.cuda.is_available(), torch.version.cuda, gpu_name)
    config = {"device": str(device), "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": gpu_name,
              "seed": base.SEED, "fixed_threshold": base.THRESHOLD,
              "input_dir": str(args.output_dir), "data_root": str(args.data_root),
              "manifest_sha256": base.sha256(args.output_dir / "dataset_manifest.csv"),
              "split_sha256": base.sha256(args.output_dir / "locked_split.csv"),
              "index_sha256": base.sha256(args.index), "b7_sha256": base.sha256(args.b7_weights),
              "yolo_sha256": base.sha256(args.yolo_weights), "folds": args.folds,
              "batch_size": args.batch_size, "epochs": args.epochs, "patience": args.patience,
              "augmentations": {"moderate": "flip 0.5, rotation 10, brightness/contrast 0.2, blur p=0.1 sigma=0.1-0.5"},
              "holdout_evaluation": "internal holdout" if args.evaluate_holdout else "not performed"}
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    random.seed(base.SEED); np.random.seed(base.SEED); torch.manual_seed(base.SEED)
    if device.type == "cuda": torch.cuda.manual_seed_all(base.SEED)
    # Process only development images when holdout evaluation is explicitly skipped.
    selected_df = df if args.evaluate_holdout else df[df.Split == "development"].copy()
    seg = base.crop_images(selected_df, args, out)
    seg.to_csv(out / "tables" / "segmentation_all.csv", index=False, encoding="utf-8-sig")
    seg.loc[seg.Processing_Status != "success"].to_csv(out / "tables" / "segmentation_failures.csv", index=False, encoding="utf-8-sig")
    seg.groupby(["Split", "Label", "Processing_Status"], dropna=False).size().reset_index(name="n_images").to_csv(
        out / "tables" / "segmentation_counts.csv", index=False, encoding="utf-8-sig")
    usable = seg[seg.Processing_Status == "success"].copy()
    dev = usable[usable.Split == "development"].reset_index(drop=True)
    test = usable[usable.Split == "holdout"].reset_index(drop=True)
    if dev.Participant_ID.nunique() < args.folds or dev.Label.nunique() != 2:
        raise ValueError("Insufficient usable development workers or classes for grouped CV")
    fold_map = pd.read_csv(args.input_dir / "development_folds.csv", dtype={"Image_ID": str, "Participant_ID": str})
    if fold_map.Image_ID.duplicated().any() or set(fold_map.Image_ID) != set(dev.Image_ID):
        raise ValueError("Usable development images differ from the saved manuscript folds")
    if fold_map.groupby("Participant_ID").fold.nunique().max() != 1:
        raise ValueError("A participant occurs in more than one validation fold")
    mapped = dev[["Image_ID", "Participant_ID"]].merge(fold_map, on=["Image_ID", "Participant_ID"],
                                                     how="left", validate="one_to_one", sort=False)
    if mapped.fold.isna().any() or set(mapped.fold) != set(range(1, args.folds + 1)):
        raise ValueError("Saved fold mapping does not match the requested number of folds")
    fold_ids = dev.Image_ID.map(fold_map.set_index("Image_ID").fold).to_numpy()
    splits = [(np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f))
              for f in range(1, args.folds + 1)]
    rows, threshold_rows, comparison_rows = [], [], []

    # Evaluate the original SLID-trained B7 without any external fine-tuning.
    # This is a single comparator for the adjusted augmentation experiment.
    baseline_model = base.build_model(args.b7_weights, device, "head_only")
    baseline_dev = base.predict(baseline_model, dev, args, device)
    baseline_dev.to_csv(out / "predictions" / "SLID_B7_unfinetuned_development.csv", index=False)
    baseline_youden = youden_result(baseline_dev, "Direct development-set descriptive ROC")
    plots(baseline_dev, "SLID B7 unfinetuned development", out / "images" / "SLID_B7_unfinetuned_development")
    threshold_rows.append({"augmentation": "none", "strategy": "SLID_B7_unfinetuned",
        "method": "Direct development-set ROC; pretrained checkpoint, no worker-data fitting",
        "threshold": baseline_youden["threshold"], "sensitivity": baseline_youden["sensitivity"],
        "specificity": baseline_youden["specificity"],
        "note": "Descriptive threshold only; fixed evaluation threshold remains 0.2226"})
    comparison_rows.append(comparison_row(
        "final_50_10_b32", "none", "SLID_B7_unfinetuned", "development_reference",
        base.metrics(baseline_dev), args.epochs, args.patience, baseline_youden,
        "Original SLID B7 checkpoint; no external fine-tuning."))
    if args.evaluate_holdout:
        baseline_hold = base.predict(baseline_model, test, args, device)
        baseline_hold.to_csv(out / "predictions" / "SLID_B7_unfinetuned_holdout.csv", index=False)
        baseline_hold_youden = youden_result(baseline_hold, "Internal holdout descriptive ROC")
        plots(baseline_hold, "SLID B7 unfinetuned internal holdout", out / "images" / "SLID_B7_unfinetuned_holdout")
        baseline_ci = base.bootstrap_ci(baseline_hold, args.bootstrap_reps, base.SEED)
        comparison_rows.append(comparison_row(
            "final_50_10_b32", "none", "SLID_B7_unfinetuned", "internal_holdout",
            base.metrics(baseline_hold), args.epochs, args.patience, baseline_hold_youden,
            "Internal worker-level holdout; no fine-tuning applied.", worker_ci=baseline_ci))
        (out / "tables" / "SLID_B7_unfinetuned_holdout_results.json").write_text(
            json.dumps({"evaluation": "internal worker-level holdout",
                        "metrics": base.metrics(baseline_hold),
                        "youden": baseline_hold_youden,
                        "worker_bootstrap_95ci": base.bootstrap_ci(baseline_hold, args.bootstrap_reps, base.SEED)},
                       indent=2, allow_nan=False), encoding="utf-8")
    del baseline_model
    # Only the prespecified adjusted augmentation is trained in the current run.
    for augmentation in ("moderate",):
        args.augmentation = augmentation
        for strategy in ("head_only", "last_stage_head"):
            predictions, best_epochs = [], []
            for fold, (tr, va) in enumerate(splits, 1):
                # Reset per fold so the two fine-tuning strategies are reproducible.
                fold_seed = base.SEED + fold
                random.seed(fold_seed); np.random.seed(fold_seed); torch.manual_seed(fold_seed)
                if device.type == "cuda": torch.cuda.manual_seed_all(fold_seed)
                train = dev.iloc[tr].reset_index(drop=True); val = dev.iloc[va].reset_index(drop=True)
                if train.Label.nunique() != 2:
                    raise ValueError(f"Fold {fold} training set lacks a class")
                epoch, loss, pred = base.train_fold(train, val, strategy, args, device)
                pred["fold"] = fold; predictions.append(pred); best_epochs.append(epoch)
                m = base.metrics(pred)
                rows.append({"augmentation": augmentation, "strategy": strategy, "fold": fold,
                    "best_epoch": epoch, "best_val_loss": loss, "n_val_images": len(val),
                    "n_val_workers": val.Participant_ID.nunique(),
                    "positive_workers": val.loc[val.Label == "cataract", "Participant_ID"].nunique(),
                    "negative_workers": val.loc[val.Label == "negative", "Participant_ID"].nunique(),
                    "positive_images": int((val.Label == "cataract").sum()),
                    "negative_images": int((val.Label == "negative").sum()),
                    "auc": m["auc"], "sensitivity": m["sensitivity"], "specificity": m["specificity"]})
            oof = pd.concat(predictions, ignore_index=True)
            name = f"{augmentation}_{strategy}"
            oof.to_csv(out / "predictions" / f"{name}_development_oof.csv", index=False)
            fpr, tpr, thresholds = plots(oof, name + " development OOF", out / "images" / (name + "_development"))
            oof_youden = youden_result(oof, "Development OOF descriptive ROC")
            threshold_rows.append({"augmentation": augmentation, "strategy": strategy,
                "method": "Youden on development OOF; threshold uses >=", "threshold": oof_youden["threshold"],
                "sensitivity": oof_youden["sensitivity"], "specificity": oof_youden["specificity"],
                "note": "Development out-of-fold threshold; descriptive only and not applied to holdout"})
            comparison_rows.append(comparison_row(
                "final_50_10_b32", augmentation, strategy, "development_oof",
                base.metrics(oof), args.epochs, args.patience, oof_youden,
                "Grouped 5-fold development out-of-fold prediction.",
                selected_epoch=int(np.median(best_epochs))))
            if args.evaluate_holdout:
                if test.empty or test.Label.nunique() != 2:
                    raise ValueError("Usable holdout lacks a class")
                model = fit_final(dev, strategy, max(1, int(np.median(best_epochs))), args, device)
                torch.save(model.state_dict(), out / "weights" / (name + "_final.pth"))
                hold = base.predict(model, test, args, device)
                hold.to_csv(out / "predictions" / (name + "_holdout.csv"), index=False)
                plots(hold, name + " internal holdout", out / "images" / (name + "_holdout"))
                export_errors(hold, test, out, name)
                hold_ci = base.bootstrap_ci(hold, args.bootstrap_reps, base.SEED)
                result = {"evaluation": "internal holdout; threshold fixed at 0.2226",
                          "metrics": base.metrics(hold),
                          "youden": youden_result(hold, "Internal holdout descriptive ROC; not used for model selection"),
                          "worker_bootstrap_95ci": hold_ci}
                (out / "tables" / (name + "_holdout_results.json")).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
                comparison_rows.append(comparison_row(
                    "final_50_10_b32", augmentation, strategy, "internal_holdout",
                    result["metrics"], args.epochs, args.patience, result["youden"],
                    "Internal worker-level holdout. Interpret cautiously if participants overlap prior analyses.",
                    selected_epoch=int(np.median(best_epochs)), worker_ci=hold_ci))
                del model
    pd.DataFrame(rows).to_csv(out / "tables" / "development_cv.csv", index=False)
    summary = pd.DataFrame(rows).groupby(["augmentation", "strategy"]).agg(
        mean_val_loss=("best_val_loss", "mean"), sd_val_loss=("best_val_loss", "std"),
        median_epoch=("best_epoch", "median"), mean_auc=("auc", "mean"),
        mean_sensitivity=("sensitivity", "mean"), mean_specificity=("specificity", "mean")
    ).reset_index()
    summary.to_csv(out / "tables" / "development_cv_summary.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(out / "tables" / "development_youden_thresholds.csv", index=False)
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(out / "tables" / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    (out / "tables" / "comparison_summary.json").write_text(
        json.dumps(comparison_rows, indent=2, allow_nan=False), encoding="utf-8")

    # Compact current holdout table: unfinetuned B7 plus both fine-tuning strategies.
    current_holdout = comparison_df[
        (comparison_df.experiment_version == "final_50_10_b32") &
        (comparison_df.evaluation == "internal_holdout")
    ].copy()
    current_holdout.to_csv(out / "tables" / "holdout_three_model_comparison.csv", index=False, encoding="utf-8-sig")
    current_holdout.to_json(out / "tables" / "holdout_three_model_comparison.json",
                            orient="records", indent=2, force_ascii=False)
    report = ["# EfficientNet-B7 worker fine-tuning and validation", "",
              f"Fixed classification threshold: {base.THRESHOLD} (strict >).", "",
              f"Processed images: {len(seg)}; segmentation failures: {(seg.Processing_Status != 'success').sum()}.",
              f"Device: {device}; GPU: {gpu_name or 'CPU'}. Batch size: {args.batch_size}.",
              "Training uses the adjusted augmentation, cross-entropy, maximum 50 epochs and early-stopping patience 10.",
              "The worker-level holdout was not used for training or model selection.", "",
              "## Dataset split", "",
              "| Split | Workers | Negative photos | Cataract photos | Total photos |",
              "|---|---:|---:|---:|---:|"]
    for split_name in ("development", "holdout"):
        part = df[df.Split == split_name]
        report.append(f"| {split_name} | {part.Participant_ID.nunique()} | {int((part.Label == 'negative').sum())} | {int((part.Label == 'cataract').sum())} | {len(part)} |")
    report.extend(["", "## Development grouped cross-validation", "",
              "| Augmentation | Strategy | Mean validation loss | Mean AUC | Mean sensitivity | Mean specificity |",
              "|---|---|---:|---:|---:|---:|"])
    for row in summary.itertuples(index=False):
        report.append(f"| {row.augmentation} | {row.strategy} | {row.mean_val_loss:.4f} | {row.mean_auc:.4f} | {row.mean_sensitivity:.4f} | {row.mean_specificity:.4f} |")
    report.extend(["", "## Development Youden thresholds", "",
        "Thresholds are exploratory, based on pooled out-of-fold scores and the >= convention. "
        "Epoch selection used each validation fold, so these estimates may be optimistic. "
        "They were not applied to holdout evaluation.", "",
        "| Augmentation | Strategy | Threshold | Sensitivity | Specificity |", "|---|---|---:|---:|---:|"])
    for row in threshold_rows:
        report.append(f"| {row['augmentation']} | {row['strategy']} | {row['threshold']:.6f} | {row['sensitivity']:.4f} | {row['specificity']:.4f} |")
    report.extend(["", "## Three-model holdout comparison", "",
        "This table contains the unfinetuned SLID B7 and the two fine-tuning strategies under the adjusted augmentation only.", "",
        "| Strategy | AUC | Sensitivity | Specificity | Balanced accuracy | Accuracy | Precision | F1 | TN | FP | FN | TP |", 
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for item in current_holdout.to_dict("records"):
        report.append("| {strategy} | {auc} | {sensitivity} | {specificity} | {balanced_accuracy} | {accuracy} | {precision} | {f1} | {tn} | {fp} | {fn} | {tp} |".format(
            strategy=item["strategy"],
            auc="" if pd.isna(item["auc"]) else f"{item['auc']:.4f}",
            sensitivity="" if pd.isna(item["sensitivity"]) else f"{item['sensitivity']:.4f}",
            specificity="" if pd.isna(item["specificity"]) else f"{item['specificity']:.4f}",
            balanced_accuracy="" if pd.isna(item["balanced_accuracy"]) else f"{item['balanced_accuracy']:.4f}",
            accuracy="" if pd.isna(item["accuracy"]) else f"{item['accuracy']:.4f}",
            precision="" if pd.isna(item["precision"]) else f"{item['precision']:.4f}",
            f1="" if pd.isna(item["f1"]) else f"{item['f1']:.4f}",
            tn=int(item["tn"]), fp=int(item["fp"]), fn=int(item["fn"]), tp=int(item["tp"])))
    report.extend(["", "## Validation scope", "",
        "This is worker-level internal holdout validation from the same source cohort used in prior analyses, not a new independent external validation cohort. The holdout was excluded from model fitting and selection in this run. Because results from an earlier split of this source cohort were already inspected before this project was created, treat this rerun as a revised internal comparison rather than a fully untouched confirmatory test. A new independent worker cohort is needed for confirmatory external validation.",
        "", "## Output guide", "",
        "`tables/holdout_three_model_comparison.csv` is the main model comparison.",
        "`tables/development_cv_summary.csv` summarizes grouped cross-validation for the two trained models.",
        "`tables/segmentation_failures.csv` lists images that could not be segmented.",
        "False-positive and false-negative lists and images are exported separately for the two fine-tuned models only.",
        "ROC Youden thresholds are descriptive and do not replace the fixed 0.2226 threshold.",
        "The holdout is worker-level internal validation; independent-validation claims require participants not previously used in model development."])
    (out / "Final_Report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Results:", out)


if __name__ == "__main__":
    main()
