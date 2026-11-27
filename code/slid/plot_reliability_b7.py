"""
Redraw the EfficientNet-B7 reliability diagram on the SLID internal comparison set.

Why the original figure looked alarming:
  EfficientNet-B7 emits a strongly bimodal probability distribution on this test
  set.  With sklearn's default uniform binning (10 equal-width bins) 83% of the
  461 images fall into [0.0, 0.1) and 8.7% into [0.9, 1.0).  The eight middle
  bins hold only 1-6 images each, so their "fraction of positives" can only take
  quantised values (0, 1/6, 1/2, 1, ...) and the connecting line zig-zags across
  the diagonal.  That is a small-sample artefact, not miscalibration.

Changes versus the original plot (reliability_curve_EfficientNetB7_oldstyle_backup.png):
  1. Wilson 95% confidence intervals as error bars, so the uncertainty of each
     bin is visible instead of implied.
  2. Marker area scaled by sqrt(n), so sparse bins are obviously sparse.
  3. Sample size annotated for sparse bins (n <= 10).
  4. Lower panel: histogram of predicted probabilities (log scale) documenting
     the bimodality that produces the sparse middle bins.
  5. Brier score and ECE printed on the figure, since those are the numbers that
     actually quantify calibration.

Outputs:
  output/visualizations/reliability_curve_EfficientNetB7.png
  output/visualizations/reliability_curve_EfficientNetB7.pdf
  output/reliability_bins_EfficientNetB7.csv
"""

import csv
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------- configuration -----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_DIR = os.path.abspath(os.environ.get("SLID_OUTPUT_DIR", os.path.join(BASE_DIR, "results", "slid")))
CROP_DIR = os.path.join(OUTPUT_DIR, "cropped_pupils")
VIZ_DIR = os.path.join(OUTPUT_DIR, "visualizations")
CKPT = os.path.join(BASE_DIR, "weights", "slid", "EfficientNetB7_best.pth")

MODEL_NAME = "EfficientNet-B7"
N_BINS = 10
BATCH_SIZE = 16


def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def load_test_probabilities():
    """Run the frozen checkpoint over the held-out test crops.

    Results are cached and invalidated automatically when the checkpoint changes,
    so the figure can be regenerated in seconds without re-running inference.
    """
    cache = os.path.join(OUTPUT_DIR, "_b7_test_probs.npy")
    cache_labels = os.path.join(OUTPUT_DIR, "_b7_test_labels.npy")
    stamp_file = os.path.join(OUTPUT_DIR, "_b7_test_probs.stamp")
    stamp = "%.0f" % os.path.getmtime(CKPT)

    if os.path.exists(cache) and os.path.exists(cache_labels) and os.path.exists(stamp_file):
        if open(stamp_file).read().strip() == stamp:
            return np.load(cache_labels), np.load(cache)

    net = models.efficientnet_b7(weights=None)
    in_features = net.classifier[1].in_features
    net.classifier = nn.Sequential(nn.Dropout(p=0.2, inplace=True), nn.Linear(in_features, 2))
    net.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False))
    net.eval()

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    records = list(csv.DictReader(open(os.path.join(BASE_DIR, "data", "slid", "splits", "test.csv"))))
    labels = np.array([int(r["label"]) for r in records])
    tensors = [
        tf(Image.open(os.path.join(CROP_DIR, "test", os.path.basename(r["path"]))).convert("RGB"))
        for r in records
    ]

    probs = []
    with torch.no_grad():
        for i in range(0, len(tensors), BATCH_SIZE):
            batch = torch.stack(tensors[i:i + BATCH_SIZE])
            probs.append(torch.softmax(net(batch), dim=1)[:, 1].numpy())
    probs = np.concatenate(probs)

    np.save(cache, probs)
    np.save(cache_labels, labels)
    open(stamp_file, "w").write(stamp)
    return labels, probs


def bin_statistics(y_true, y_prob, n_bins=N_BINS):
    """Per-bin sample size, observed rate and Wilson CI on uniform bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        closed_right = hi >= 1.0
        mask = (y_prob >= lo) & ((y_prob <= hi) if closed_right else (y_prob < hi))
        n = int(mask.sum())
        if n == 0:
            continue
        k = int(y_true[mask].sum())
        ci_lo, ci_hi = wilson_ci(k, n)
        rows.append({
            "bin_lo": lo, "bin_hi": hi, "n": n, "positives": k,
            "mean_pred": float(y_prob[mask].mean()), "obs_rate": k / n,
            "ci_lo": ci_lo, "ci_hi": ci_hi,
        })
    return edges, rows


def main():
    os.makedirs(VIZ_DIR, exist_ok=True)
    y_true, y_prob = load_test_probabilities()
    edges, rows = bin_statistics(y_true, y_prob)

    brier = brier_score_loss(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    acc = accuracy_score(y_true, (y_prob >= 0.5).astype(int))
    ece = sum(r["n"] / len(y_true) * abs(r["obs_rate"] - r["mean_pred"]) for r in rows)

    xs = np.array([r["mean_pred"] for r in rows])
    ys = np.array([r["obs_rate"] for r in rows])
    ns = np.array([r["n"] for r in rows])
    yerr = np.vstack([ys - np.array([r["ci_lo"] for r in rows]),
                      np.array([r["ci_hi"] for r in rows]) - ys])

    fig, (ax, axh) = plt.subplots(
        2, 1, figsize=(6.4, 5.6), sharex=True,
        gridspec_kw=dict(height_ratios=[3.2, 0.95], hspace=0.10))

    # ---- top panel: reliability curve ----
    ax.plot([0, 1], [0, 1], ls="--", lw=1.2, c="0.35", zorder=1,
            label="Perfectly calibrated")
    ax.errorbar(xs, ys, yerr=yerr, fmt="none", ecolor="C0", elinewidth=1.1,
                capsize=3.5, zorder=3)
    ax.scatter(xs, ys, s=22 + 340 * np.sqrt(ns / ns.max()), c="C0", zorder=4,
               label="%s (markers scaled by sqrt(n); bars = Wilson 95%% CI)" % MODEL_NAME)

    for r in rows:
        if r["n"] <= 10:
            if r["obs_rate"] > 0.9:
                ax.annotate("n=%d" % r["n"], (r["mean_pred"], r["obs_rate"]),
                            textcoords="offset points", xytext=(14, -2),
                            ha="left", fontsize=7.5, color="0.25")
            else:
                ax.annotate("n=%d" % r["n"], (r["mean_pred"], r["obs_rate"]),
                            textcoords="offset points", xytext=(0, 10),
                            ha="center", fontsize=7.5, color="0.25")

    ax.set_ylabel("Observed fraction of positives", fontsize=10)
    ax.set_ylim(-0.35, 1.45)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xlim(-0.02, 1.02)
    ax.set_title("Reliability diagram - %s\nSLID internal comparison set" % MODEL_NAME,
                 fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0.012, 0.995), fontsize=8.0, framealpha=0.95, borderpad=0.45, labelspacing=0.5, handletextpad=0.7)
    ax.grid(alpha=0.3)

    # ---- summary box: parked in the empty strip below y = 0 ----
    # Observed rates are never negative, so below y = 0 the axes can only hold
    # the grid and this box - never a reliability point or a Wilson CI bar.  The
    # lower y limit is padded by exactly what the rendered box needs (plus the
    # radius of the largest marker), so the box cannot cover data no matter how
    # the numbers change.
    summary = ("n = %d images (%d positive, %.1f%%)\n"
               "Positive rate = %.3f    Mean predicted = %.3f\n"
               "Brier = %.4f    ECE (%d bins) = %.4f\n"
               "AUROC = %.4f    Accuracy = %.4f") % (
        len(y_true), int(y_true.sum()), 100 * y_true.mean(),
        y_true.mean(), y_prob.mean(), brier, N_BINS, ece, auc, acc)
    summary_artist = ax.text(
        0.99, 0.025, summary, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.9, linespacing=1.40,
        bbox=dict(boxstyle="round,pad=0.40", fc="white", ec="0.7", alpha=0.95))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_px = ax.get_window_extent(renderer)
    box_top = (summary_artist.get_window_extent(renderer).y1 - ax_px.y0) / ax_px.height
    marker_px = 0.5 * np.sqrt(22 + 340 * np.sqrt(ns / ns.max())).max() * fig.dpi / 72.0
    clearance = box_top + marker_px / ax_px.height + 0.02
    y_top = ax.get_ylim()[1]
    ax.set_ylim(y_top * clearance / (clearance - 1.0), y_top)

    # ---- bottom panel: prediction histogram ----
    counts, _ = np.histogram(y_prob, bins=edges)
    axh.hist(y_prob, bins=edges, color="C0", alpha=0.75, edgecolor="white")
    axh.set_yscale("log")
    for lo, hi, n in zip(edges[:-1], edges[1:], counts):
        if n > 0:
            axh.annotate(str(n), ((lo + hi) / 2.0, n), textcoords="offset points",
                         xytext=(0, 3), ha="center", fontsize=7.2, color="0.25")
    axh.set_ylabel("Images\n(log scale)", fontsize=9)
    axh.set_xlabel("Predicted probability of lens opacity (class 1)", fontsize=10)
    axh.set_ylim(0.7, max(counts) * 4.0)
    axh.grid(alpha=0.3)

    tag = MODEL_NAME.replace("-", "")
    png_path = os.path.join(VIZ_DIR, "reliability_curve_%s.png" % tag)
    pdf_path = os.path.join(VIZ_DIR, "reliability_curve_%s.pdf" % tag)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    csv_path = os.path.join(OUTPUT_DIR, "reliability_bins_%s.csv" % tag)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["bin_lo", "bin_hi", "n", "positives",
                                               "mean_pred", "obs_rate", "ci_lo", "ci_hi"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                             for k, v in r.items()})

    print("n = %d, positives = %d" % (len(y_true), int(y_true.sum())))
    print("Brier = %.4f   ECE = %.4f   AUROC = %.4f   Acc = %.4f" % (brier, ece, auc, acc))
    print()
    print("%14s %6s %5s %9s %10s  95%% CI" % ("bin", "n", "pos", "mean P", "obs rate"))
    for r in rows:
        print("  [%.1f,%.1f)%7d %5d %9.3f %10.3f  [%.3f, %.3f]" % (
            r["bin_lo"], r["bin_hi"], r["n"], r["positives"],
            r["mean_pred"], r["obs_rate"], r["ci_lo"], r["ci_hi"]))
    print()
    print("saved:", png_path)
    print("saved:", pdf_path)
    print("saved:", csv_path)


if __name__ == "__main__":
    main()
