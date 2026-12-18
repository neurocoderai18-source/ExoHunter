"""Thresholds and reliability of the catalogue classifier."""

import numpy as np
from sklearn import metrics as m


def threshold(y, p):
    grid = np.arange(0.05, 0.951, 0.01)
    scores = [m.balanced_accuracy_score(y, p >= t) for t in grid]
    return float(max(zip(scores, grid), key=lambda x: (x[0], -abs(x[1] - 0.5)))[1])


def calibration(y, p):
    bins = np.minimum(9, (10 * p).astype(int))
    return [
        (p[bins == i].mean(), y[bins == i].mean(), (bins == i).sum())
        for i in np.unique(bins)
    ]


def metrics(y, p, cut):
    pred = p >= cut
    tn, fp, fn, tp = m.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pr, rec, _ = m.precision_recall_curve(y, p)
    return dict(
        n=len(y),
        threshold=cut,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=m.accuracy_score(y, pred),
        balanced=m.balanced_accuracy_score(y, pred),
        precision=m.precision_score(y, pred, zero_division=0),
        recall=tp / (tp + fn),
        specificity=tn / (tn + fp),
        f1=m.f1_score(y, pred, zero_division=0),
        roc_auc=m.roc_auc_score(y, p),
        pr_auc=m.auc(rec, pr),
        ap=m.average_precision_score(y, p),
        fpr=fp / (fp + tn),
        fnr=fn / (tp + fn),
        mcc=m.matthews_corrcoef(y, pred),
        brier=np.mean((p - y) ** 2),
        ece=sum(abs(a - b) * n for a, b, n in calibration(y, p)) / len(y),
    )


def uncertainty(scores, cut):
    p = scores.mean(axis=0)
    q = np.clip(p.astype(float), 1e-12, 1 - 1e-12)
    entropy = -q * np.log2(q) - (1 - q) * np.log2(1 - q)
    confidence = np.where(p >= cut, p, 1 - p)
    return dict(
        score=p,
        confidence=confidence,
        entropy=entropy,
        disagreement=scores.std(axis=0),
        prediction=(p >= cut).astype(int),
        abstain=confidence < 0.8,
    )


def bootstrap(y, p, cut, hosts, reps=1000):
    # Each sampled cluster contains every event for that star.
    rng = np.random.default_rng(441)
    blocks = [np.where(hosts == h)[0] for h in np.unique(hosts)]
    stats = []
    for _ in range(reps):
        i = np.concatenate(
            [blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]
        )
        if len(np.unique(y[i])) < 2:
            continue
        pr, r, _ = m.precision_recall_curve(y[i], p[i])
        stats.append([np.mean((p[i] >= cut) == y[i]), m.auc(r, pr)])
    return np.quantile(stats, [0.025, 0.975], axis=0)
