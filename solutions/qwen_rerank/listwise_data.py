"""Build the same out-of-fold shortlists as ensemble_v1, plus BM25 and text."""
import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from learned_rank import pairs, signals
from pipeline import ROOT, rank
from retrieval import ROLES, bm25_scores, by_product, read_split


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def documents(frame):
    return [tokenize(t)[:40] + ["<sep>"] + tokenize(x)[:96]
            for t, x in zip(frame.title, frame.text, strict=True)]


def encode(sequences, vocab, width):
    out = np.zeros((len(sequences), width), dtype=np.int32)
    for i, words in enumerate(sequences):
        ids = [vocab.get(w, 1) for w in words[:width]]
        out[i, :len(ids)] = ids
    return out


def bm25_views(train, query):
    def excerpt(frame):
        return frame.title + "\n" + frame.text.str.split().str.join(" ").str[:1400]

    for docs, queries in [(train.title, query.title), (excerpt(train), excerpt(query))]:
        scores = bm25_scores(docs, queries)
        scores /= np.maximum(scores.max(axis=1, keepdims=True), 1e-10)
        yield scores, rank(scores, 3)


def bm25_features(views, groups, ids, n_labels):
    features = []
    for scores, top in views:
        best = by_product(scores, groups, n_labels)
        near = np.take_along_axis(best, ids, axis=1)
        matched = ids[:, :, None] == groups[top][:, None, :]
        votes = np.take_along_axis(scores, top, axis=1)[:, None, :] * matched
        features.extend([near, near - best.max(axis=1, keepdims=True), votes.sum(axis=2)])
    return np.stack(features, axis=2).astype(np.float32)


def fold_features(source, query, inventories):
    views = list(bm25_views(source, query))
    for role, names, counts, matrices in signals(source, query[["title", "text"]]):
        ids, x = pairs(counts, matrices)
        groups = np.searchsorted(names, source[role].to_numpy())
        bm = bm25_features(views, groups, ids, len(names))
        # Fold-local labels may be missing from the shortlist vocabulary.
        global_ids = np.searchsorted(inventories[role], names)[ids]
        yield role, global_ids, x, bm


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    train = read_split("train", gold=True).drop_duplicates(["title", "text"]).reset_index(drop=True)
    valid = read_split("valid")
    seen = set(zip(train.title, train.text))
    valid = valid.loc[[(t, x) not in seen for t, x in zip(valid.title, valid.text)]]
    inventories = {role: np.unique(train[role]).astype(str) for role in ROLES}
    train_docs = documents(train)
    counts = Counter(w for doc in train_docs for w in doc)
    words = {w for w, count in counts.items() if count >= 2}
    words.update(w for names in inventories.values() for name in names for w in tokenize(name))
    vocab = {w: i for i, w in enumerate(sorted(words), start=2)}
    docs = encode(train_docs + documents(valid), vocab, 137)

    samples = {r: [] for r in ROLES}
    folds = KFold(4, shuffle=True, random_state=42)
    for i, (tr, va) in enumerate(folds.split(train)):
        print("Fold", i, flush=True)
        for role, ids, x, bm in fold_features(train.iloc[tr], train.iloc[va], inventories):
            y = inventories[role][ids] == train.iloc[va][role].to_numpy()[:, None]
            samples[role].append((va, ids, x, bm, y))

    print("Valid", flush=True)
    for role, ids, x, bm in fold_features(train, valid, inventories):
        rows, t_ids, t_x, t_bm, y = [np.concatenate(a) for a in zip(*samples[role])]
        order = np.argsort(rows)
        np.testing.assert_array_equal(rows[order], train.index)
        names = inventories[role]
        np.savez_compressed(out / f"{role}.npz", names=names, valid_rows=valid.index.to_numpy(),
                            ids=np.concatenate([t_ids[order], ids]), x=np.concatenate([t_x[order], x]),
                            bm=np.concatenate([t_bm[order], bm]), y=y[order], docs=docs,
                            labels=encode([tokenize(s) for s in names], vocab, 14), vocab=len(vocab)+2)
        print(role, y.sum(), "positive lists of", len(y), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "listwise_v1")
    with threadpool_limits(limits=4):
        prepare(parser.parse_args().out)
