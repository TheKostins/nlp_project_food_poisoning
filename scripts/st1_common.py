"""Shared data contract for both Windows Python environments."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV = "b71168088212f0a13688514e4fc288a86106c4e4"
KEYS = ("hazard-category", "product-category")
N = 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def save(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def rows(name):
    with (ROOT / f"data/incidents_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return [dict(r, uid=name + ":" + r[""]) for r in csv.DictReader(f)]


def blind_test():
    return [{**{k:r[k] for k in ("", "title", "text")}, "uid":"test:"+r[""]}
            for r in rows("test_unlabeled")]


def dataset():
    train = rows("train")
    seen = {(r["title"], r["text"]) for r in train}
    valid = [r for r in rows("valid") if (r["title"], r["text"]) not in seen]
    names = [sorted({r[k] for r in train}) for k in KEYS]
    return train, valid, names


def targets(records, names):
    return np.array([[v.index(r[k]) for k, v in zip(KEYS, names)] for r in records], dtype=np.int64)


def stratify(train, names):
    groups = {}
    for i, r in enumerate(train):
        key = " ".join(r["text"].casefold().split()) or r["title"].casefold().strip()
        groups.setdefault(key, []).append(i)
    y = targets(train, names)
    features = np.column_stack([np.eye(len(v))[y[:, j]] for j, v in enumerate(names)] + [np.ones(len(y))])
    totals = features.sum(0)
    counts = np.zeros((N, len(totals)))
    parts = np.empty(len(train), dtype=int)
    # Greedy incremental squared imbalance across both marginals and fold size.
    weights = 1 / totals
    weights[-1] *= 4
    blocks = [(idx, features[idx].sum(0)) for idx in groups.values()]
    blocks.sort(key=lambda b: (totals[b[1] > 0].min(), -len(b[0])))
    for idx, hist in blocks:
        f = int(np.argmin(((2 * counts + hist) * hist * weights).sum(1)))
        counts[f] += hist
        parts[idx] = f
    return parts


def indices(parts, fold, n_query, test=False):
    held = np.flatnonzero(parts == fold)
    query = np.arange(len(parts), len(parts) + n_query)
    return np.flatnonzero(parts != fold), query if test else np.r_[held, query]


def f1(y, p):
    if not len(y):
        return 0.
    n = int(max(y.max(), p.max())) + 1
    den = np.bincount(y, minlength=n) + np.bincount(p, minlength=n)
    tp = np.bincount(y[y == p], minlength=n)
    return float((2 * tp[den > 0] / den[den > 0]).mean())


def metrics(y, probs):
    h, p = [a.argmax(1) for a in probs]
    ok = h == y[:, 0]
    hf, pf = f1(y[:, 0], h), f1(y[ok, 1], p[ok])
    return dict(st1=(hf + pf) / 2, hazard_f1=hf, product_f1=pf, hazard_correct=int(ok.sum()),
                hazard_acc=float(ok.mean()), product_acc=float((p == y[:, 1]).mean()))
