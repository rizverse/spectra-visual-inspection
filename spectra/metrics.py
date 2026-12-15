"""Binary-mask and threshold-free ranking metrics."""
import numpy as np


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def mask_counts(prediction, truth, valid):
    return {
        "tp": int((prediction & truth & valid).sum()),
        "fp": int((prediction & ~truth & valid).sum()),
        "fn": int((~prediction & truth & valid).sum()),
    }


def mask_summary(rows):
    tp, fp, fn = (sum(row[name] for row in rows) for name in ("tp", "fp", "fn"))
    return dict(tp=tp, fp=fp, fn=fn, f1=ratio(2 * tp, 2 * tp + fp + fn),
                iou=ratio(tp, tp + fp + fn))


def rank_metrics(scores, labels, include_auc=True):
    """Group equal scores before accumulating precision or ROC points."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives:
        return {"ap": None, "auroc": None}
    order = np.argsort(scores, kind="stable")[::-1]
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(scores) - 1]
    tp = np.cumsum(labels[order])[ends]
    fp = ends + 1 - tp
    delta_tp = np.diff(tp, prepend=0)
    ap = float(np.dot(delta_tp, tp / (ends + 1)) / positives)
    auc = None
    if include_auc and negatives:
        auc = float(np.dot(np.diff(fp, prepend=0), tp - delta_tp / 2)
                    / (positives * negatives))
    return {"ap": ap, "auroc": auc}


def timings(milliseconds):
    return dict(n=len(milliseconds), median_ms=float(np.median(milliseconds)),
                p95_ms=float(np.percentile(milliseconds, 95)))
