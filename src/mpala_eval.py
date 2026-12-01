"""Evaluation for muzzle identification: open-set retrieval, k-shot enrolment, verification, bootstrap CIs."""
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, balanced_accuracy_score, f1_score


def retrieval_metrics(E, labels, exclude_groups=None, ks=(1, 5)):
    """Leave-one-out retrieval among the given images (all of them unseen animals).
    exclude_groups: optional per-image group (e.g. capture burst); candidates in the query's own group are
    removed, so a query cannot be matched to a near-identical shot taken a second earlier.
    Returns rank-k, mAP, n_queries and per-query arrays (_correct1, _valid, _ap, _top1)."""
    E = np.asarray(E, np.float32); labels = np.asarray(labels)
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    if exclude_groups is not None:
        g = np.asarray(exclude_groups)
        S[g[:, None] == g[None, :]] = -np.inf
    order = np.argsort(-S, axis=1, kind="stable")
    valid = np.take_along_axis(np.isfinite(S), order, 1)
    match = (labels[order] == labels[:, None]) & valid
    npos = match.sum(1); q = npos > 0
    prec = np.cumsum(match, 1) / np.arange(1, S.shape[1] + 1)
    ap = np.where(q, (prec * match).sum(1) / np.maximum(npos, 1), np.nan)
    res = {f"rank{k}": float(match[:, :k].any(1)[q].mean()) if q.any() else float("nan") for k in ks}
    res.update(mAP=float(np.nanmean(ap[q])) if q.any() else float("nan"), n_queries=int(q.sum()),
               _correct1=match[:, 0], _valid=q, _ap=ap, _top1=order[:, 0])
    return res


def enrollment_accuracy(E, labels, chrono, k=1):
    """Deployment protocol: each animal is enrolled with its chronologically FIRST k photos (prototype = mean
    embedding). Every later photo is a query, matched against the prototypes of all enrolled animals."""
    E = np.asarray(E, np.float32); labels = np.asarray(labels); chrono = np.asarray(chrono)
    protos, plabels, queries = [], [], []
    for a in np.unique(labels):
        idx = np.where(labels == a)[0]
        idx = idx[np.argsort(chrono[idx], kind="stable")]
        g = idx[:k]
        p = E[g].mean(0); protos.append(p / (np.linalg.norm(p) + 1e-12)); plabels.append(a)
        queries += list(idx[k:])
    if not queries:
        return dict(acc=float("nan"), n_queries=0, _correct=np.array([]), _labels=np.array([]))
    queries = np.array(queries)
    pred = np.array(plabels)[np.argmax(E[queries] @ np.stack(protos).T, 1)]
    correct = pred == labels[queries]
    return dict(acc=float(correct.mean()), n_queries=int(len(queries)), n_enrolled=len(plabels),
                _correct=correct, _labels=labels[queries])


def verification_metrics(E, labels, threshold=None, far_targets=(1e-2, 1e-3)):
    """1:1 verification over all image pairs: genuine (same animal) vs impostor cosine similarities.
    Returns EER (+ its threshold), AUC, TAR at fixed FARs and, if threshold given, FAR/FRR at it."""
    E = np.asarray(E, np.float32); labels = np.asarray(labels)
    iu = np.triu_indices(len(labels), 1)
    s = (E @ E.T)[iu]; y = labels[iu[0]] == labels[iu[1]]
    fpr, tpr, thr = roc_curve(y, s)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    out = dict(EER=float((fpr[i] + 1 - tpr[i]) / 2), EER_threshold=float(thr[i]), AUC=float(roc_auc_score(y, s)),
               n_genuine=int(y.sum()), n_impostor=int((~y).sum()), _fpr=fpr, _tpr=tpr, _gen=s[y], _imp=s[~y])
    for f in far_targets:
        out[f"TAR@FAR={f:g}"] = float(np.interp(f, fpr, tpr))
    if threshold is not None:
        out.update(FAR_at_thr=float((s[~y] >= threshold).mean()), FRR_at_thr=float((s[y] < threshold).mean()))
    return out


def bootstrap_ci(values, groups, n_boot=1000, seed=0, alpha=0.05):
    """95 % CI of a per-query mean, resampling ANIMALS (not images), because images of one cow are correlated."""
    values = np.asarray(values, float); groups = np.asarray(groups)
    u, inv = np.unique(groups, return_inverse=True)
    sums, cnts = np.bincount(inv, values, len(u)), np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(u), (n_boot, len(u)))
    stats = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def closed_set_metrics(y_true, y_pred, minority_classes=()):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = np.unique(y_true)
    mino = np.isin(y_true, list(minority_classes))
    return dict(acc=float((y_true == y_pred).mean()), balanced_acc=float(balanced_accuracy_score(y_true, y_pred)),
                macro_f1=float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
                minority_acc=float((y_true[mino] == y_pred[mino]).mean()) if mino.any() else float("nan"))