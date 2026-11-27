"""Original SLID bootstrap functions, extracted without numerical changes."""
from typing import Mapping, Dict
import numpy as np

MODEL_ORDER = ["CvT", "EfficientNetB7", "EfficientNetB4", "EfficientNetB0", "SimpleCNN"]
METRICS = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]

def _bootstrap_counts(n: int, positive_mask: np.ndarray, B: int, rng: np.random.Generator):
    pos_indices = np.flatnonzero(positive_mask)
    neg_indices = np.flatnonzero(~positive_mask)
    pos_draws = rng.integers(0, len(pos_indices), size=(B, len(pos_indices)), dtype=np.int16)
    neg_draws = rng.integers(0, len(neg_indices), size=(B, len(neg_indices)), dtype=np.int16)
    pos_counts = np.zeros((B, len(pos_indices)), dtype=np.int16)
    neg_counts = np.zeros((B, len(neg_indices)), dtype=np.int16)
    # A short row loop is memory-safe and only touches B*n (~4.6 million) draws.
    for b in range(B):
        pos_counts[b] = np.bincount(pos_draws[b], minlength=len(pos_indices))
        neg_counts[b] = np.bincount(neg_draws[b], minlength=len(neg_indices))
    return pos_indices, neg_indices, pos_counts, neg_counts


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(np.asarray(num, dtype=np.float64), dtype=np.float64)
    np.divide(num, den, out=out, where=den != 0)
    return out


def _bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    pos_indices: np.ndarray,
    neg_indices: np.ndarray,
    pos_counts: np.ndarray,
    neg_counts: np.ndarray,
) -> Mapping[str, np.ndarray]:
    n_pos = len(pos_indices)
    n_neg = len(neg_indices)
    pred_pos = y_pred[pos_indices].astype(np.float64)
    pred_neg = y_pred[neg_indices].astype(np.float64)
    tp = pos_counts @ pred_pos
    fp = neg_counts @ pred_neg
    fn = n_pos - tp
    tn = n_neg - fp
    accuracy = (tp + tn) / (n_pos + n_neg)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2.0 * tp, 2.0 * tp + fp + fn)

    # ROC-AUC is the weighted Mann–Whitney probability.  This avoids calling
    # sklearn 10,000 times and correctly handles duplicated bootstrap draws.
    p_pos = y_prob[pos_indices]
    p_neg = y_prob[neg_indices]
    pairwise = (p_pos[:, None] > p_neg[None, :]).astype(np.float64)
    pairwise += 0.5 * (p_pos[:, None] == p_neg[None, :])
    auc_num = np.einsum("bi,ij,bj->b", pos_counts.astype(np.float64), pairwise,
                        neg_counts.astype(np.float64), optimize=True)
    auc = auc_num / (n_pos * n_neg)
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "AUC": auc,
    }


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    # Direct formulas keep this script usable even if sklearn is unavailable.
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    p_pos = y_prob[y_true == 1]
    p_neg = y_prob[y_true == 0]
    auc = float(np.mean((p_pos[:, None] > p_neg[None, :]) +
                        0.5 * (p_pos[:, None] == p_neg[None, :])))
    return {"Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1-score": f1, "AUC": auc}
