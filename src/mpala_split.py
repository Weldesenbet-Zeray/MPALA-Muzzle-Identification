"""Strict animal_id partitioning (stratified by herd prefix x image-count tercile) and leakage verification."""
import re
import numpy as np
import pandas as pd


def herd_prefix(animal_id):
    m = re.match(r"[A-Za-z]+", str(animal_id))
    return m.group(0).upper() if m else "NUM"


def split_animals(animals, test_frac=0.30, val_frac_of_train=0.15, seed=42, n_bins=3):
    """animals: DataFrame indexed by animal_id with columns n_images and herd.
    Each animal goes to exactly one of train / val / test. Strata = herd x image-count tercile, with
    fractional carry-over between strata so the global proportions are exact. Returns {split: [ids]}."""
    rng = np.random.default_rng(seed)
    a = animals.copy()
    a["count_bin"] = pd.qcut(a["n_images"].rank(method="first"), q=min(n_bins, len(a)), labels=False)
    fr = np.array([(1 - test_frac) * (1 - val_frac_of_train), (1 - test_frac) * val_frac_of_train, test_frac])
    names, out, carry = ["train", "val", "test"], {"train": [], "val": [], "test": []}, np.zeros(3)
    for _, g in a.groupby(["herd", "count_bin"], sort=True):
        ids = np.array(sorted(g.index))
        rng.shuffle(ids)
        want = len(ids) * fr + carry
        n = np.clip(np.floor(want), 0, None).astype(int)
        while n.sum() > len(ids):
            j = np.argmin(np.where(n > 0, want - n, np.inf)); n[j] -= 1
        while n.sum() < len(ids):
            n[np.argmax(want - n)] += 1
        carry = want - n
        start = 0
        for name, k in zip(names, n):
            out[name] += list(ids[start:start + k]); start += k
    return {k: sorted(v) for k, v in out.items()}


def known_holdout(df, frac=0.20, min_keep=4, order_col="chrono"):
    """Closed-set holdout INSIDE the training animals: the latest `frac` of each animal's photos
    (whole later bursts where possible), only if >= min_keep photos remain for training. Returns row index."""
    idx = []
    for _, g in df.sort_values(order_col).groupby("animal_id"):
        k = int(np.floor(len(g) * frac))
        if k >= 1 and len(g) - k >= min_keep:
            idx += list(g.index[-k:])
    return pd.Index(idx)


def _popcount(x):
    return np.unpackbits(x.view(np.uint8)).reshape(*x.shape, 64).sum(-1)


def verify_splits(groups, max_hamming=4):
    """groups: {name: DataFrame[animal_id, md5, dhash]} that must be animal-disjoint.
    Asserts zero shared animal_ids and zero byte-identical files. Returns near-duplicate cross-group pairs
    (dHash Hamming <= max_hamming), which usually means the same photo was filed under two IDs."""
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ov = set(groups[a].animal_id) & set(groups[b].animal_id)
            assert not ov, f"animal_id leakage {a} <-> {b}: {sorted(ov)[:10]}"
    print("PASS  zero animal_id overlap across", " / ".join(names))
    owner = {}
    for n, d in groups.items():
        for h in d.md5:
            assert owner.setdefault(h, n) == n, f"byte-identical file in {owner[h]} and {n}"
    print(f"PASS  zero byte-identical files across splits ({len(owner)} files hashed)")
    pairs = []
    H = {n: np.array([int(h, 16) for h in d.dhash], dtype=np.uint64) for n, d in groups.items()}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for s in range(0, len(H[a]), 256):
                dist = _popcount(H[a][s:s + 256, None] ^ H[b][None, :])
                for r, c in zip(*np.where(dist <= max_hamming)):
                    pairs.append(dict(split_a=a, key_a=groups[a].index[s + r], split_b=b, key_b=groups[b].index[c],
                                      hamming=int(dist[r, c])))
    print(f"{'PASS ' if not pairs else 'WARN '} near-duplicate photos across splits (dHash <= {max_hamming} bits): {len(pairs)}")
    return pd.DataFrame(pairs)