"""Cross-fitted candidate scoring for ST2. No model server required."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from pipeline import ROOT, rank, score
from retrieval import ROLES, by_product, read_split


def kernel(train, query, **kwargs):
    tf = TfidfVectorizer(dtype=np.float32, sublinear_tf=True, **kwargs)
    x = tf.fit_transform(train)
    q = tf.transform(query)
    return (x @ x.T).toarray(), (q @ x.T).toarray()


def clean(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def label_similarity(train, query, names):
    # Fit on the fold's training documents and its labels only.
    for opts in (dict(analyzer="char_wb", ngram_range=(3, 5)), dict(ngram_range=(1, 2))):
        tf = TfidfVectorizer(dtype=np.float32, sublinear_tf=True, **opts)
        tf.fit([*train.title, *names])
        labels = tf.transform(names).T
        for texts in (query.title, query.text):
            yield (tf.transform(texts) @ labels).toarray()


def signals(train, query):
    """Cosine kernels and regularized least-squares classifiers shared by both tasks."""
    encoded = {r: np.unique(train[r], return_inverse=True, return_counts=True) for r in ROLES}
    labels = np.hstack([np.eye(len(names), dtype=np.float32)[idx]
                        for names, idx, _ in encoded.values()])
    split_at = [len(encoded["product"][0])]
    matrices = {r: [] for r in ROLES}
    views = [
        (train.title, query.title, dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2)),
        (train.text, query.text, dict(ngram_range=(1, 2), min_df=2, max_df=0.4)),
    ]
    total_gram = total_cross = 0
    for x, q, options in views:
        gram, cross = kernel(x, q, **options)
        total_gram = total_gram + 0.5 * gram
        total_cross = total_cross + 0.5 * cross
        gram.flat[::len(train) + 1] += 0.3
        pred = cross @ solve(gram, labels, assume_a="pos", overwrite_a=True)
        votes = cross**4 @ labels
        for role, part, support in zip(ROLES, np.split(pred, split_at, axis=1),
                                       np.split(votes, split_at, axis=1), strict=True):
            names, groups, _ = encoded[role]
            near = by_product(cross, groups, len(names))
            matrices[role].extend([part, near, support])
    total_gram.flat[::len(train) + 1] += 0.1
    pred = total_cross @ solve(total_gram, labels, assume_a="pos", overwrite_a=True)
    for role, part in zip(ROLES, np.split(pred, split_at, axis=1), strict=True):
        names, groups, counts = encoded[role]
        mats = matrices[role]
        mats.extend([part, by_product(total_cross, groups, len(names))])
        short = [re.sub(r" and products thereof$| fragments?$|^unauthorised substance ", "", clean(s))
                 for s in names]
        mats.extend(label_similarity(train, query, short))
        yield role, names, counts, mats


def pairs(counts, mats):
    # Shortlist for the meta-model only. Independent of the Swift lists.
    ridge, near, char_title, char_text, word_title, word_text = mats[-6:]
    coarse = ridge + 0.25 * near + char_title + char_text + word_title + word_text
    indices = rank(coarse, 30)
    features = [np.log1p(counts[indices])]
    for matrix in [*mats, coarse]:
        selected = np.take_along_axis(matrix, indices, axis=1)
        features.extend([selected, selected - matrix.max(axis=1, keepdims=True)])
    return indices, np.stack(features, axis=2).astype(np.float32)


def fit_predict(train, query, folds=4):
    train = train.drop_duplicates(["title", "text"]).reset_index(drop=True)
    samples = {role: [] for role in ROLES}
    split = KFold(folds, shuffle=True, random_state=42)
    for i, (tr, va) in enumerate(split.split(train)):
        print(f"Train fold {i + 1}/{folds}", flush=True)
        held = train.iloc[va]
        for role, names, counts, mats in signals(train.iloc[tr], held[["title", "text"]]):
            indices, features = pairs(counts, mats)
            y = names[indices] == held[role].to_numpy()[:, None]
            samples[role].append((features, y))
    print("Final fit", flush=True)
    for role, names, counts, mats in signals(train, query):
        x, y = [np.concatenate(v) for v in zip(*samples[role])]
        print(role, "positives", y.sum(), "of", y.size, flush=True)
        model = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=15, learning_rate=0.08,
                                               l2_regularization=1.0, early_stopping=False, random_state=42)
        model.fit(x.reshape(-1, x.shape[-1]), y.ravel())
        indices, test = pairs(counts, mats)
        logits = model.decision_function(test.reshape(-1, test.shape[-1])).reshape(indices.shape)
        full = np.full((len(query), len(names)), -np.inf)
        np.put_along_axis(full, indices, logits, axis=1)
        yield role, names, full


def decode(probabilities, alpha, penalty):
    """Approximate macro-F1 by replacing class counts by expected counts.

    For class c the objective uses 2*expected TP/(expected support + predicted count).
    Also reward accuracy and penalize predicting classes likely to be absent.
    Only the unlabelled batch is used. Visit rows in input order.
    """
    out = probabilities.argmax(axis=1)
    support = probabilities.sum(axis=0)
    absent = np.prod(1 - probabilities, axis=0)
    size = np.bincount(out, minlength=len(support)).astype(float)
    tp = np.bincount(out, weights=probabilities[np.arange(len(out)), out], minlength=len(support))
    for _ in range(8):
        changed = 0
        for i, prob in enumerate(probabilities):
            old = out[i]
            tp[old] -= prob[old]
            size[old] -= 1
            denom = support + size + 1e-10
            gain = (2 * prob - 2 * tp / denom) / (denom + 1)
            gain -= penalty * absent * (size == 0)
            gain = (1 - alpha) * prob + alpha * gain
            gain[prob == 0] = -np.inf
            new = gain.argmax()
            out[i] = new
            tp[new] += prob[new]
            size[new] += 1
            changed += old != new
        if not changed:
            break
    return out


DECODER_DEFAULTS = {
    "hazard": dict(temperature=2, alpha=0.5, penalty=0),
    "product": dict(temperature=1.5, alpha=1, penalty=0.38),
}


def add_votes(role, names, logits, swift):
    # The two Swift runs vote only within this model's shortlist.
    fused = logits.copy()
    for frame in swift:
        fused += 2 * (frame["swift_" + role].to_numpy()[:, None] == names)
    return fused


def select(fused, temperature, alpha, penalty):
    if alpha == 0:
        return fused.argmax(axis=1)
    return decode(softmax(fused / temperature, axis=1), alpha=alpha, penalty=penalty)


def combine(role, names, logits, swift, settings=None):
    fused = add_votes(role, names, logits, swift)
    selected = select(fused, **(DECODER_DEFAULTS[role] if settings is None else settings))
    return names[fused.argmax(axis=1)], names[selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "learned_ensemble")
    parser.add_argument("--decoder", type=Path, help="JSON file of per-role F1 decoder settings")
    parser.add_argument("--test-full", action="store_true", help="All test rows including train overlaps")
    parser.add_argument("--swift-root", type=Path, default=Path(__file__).parent / "results",
                        help="Directory containing the two Swift run directories")
    args = parser.parse_args()
    settings = json.loads(args.decoder.read_text()) if args.decoder else DECODER_DEFAULTS
    train = read_split("train", gold=True)
    split = "test" if args.test_full else "valid"
    query = read_split(split)
    if not args.test_full:
        seen = set(zip(train.title, train.text))
        query = query.loc[[(t, x) not in seen for t, x in zip(query.title, query.text)]]
    swift = []
    for run in ("lex50", "lex50_bm25_3"):
        if args.test_full:
            run = "test_" + run
        path = args.swift_root / run / "predictions.csv"
        frame = pd.read_csv(path, index_col="row_id", keep_default_na=False)
        if not frame.index.equals(query.index):
            raise ValueError(f"{run}: {split} ID mismatch")
        if set(frame.columns) == set(ROLES):
            frame = frame.add_prefix("swift_")
        swift.append(frame)
    args.out.mkdir(parents=True, exist_ok=False)
    reference = pd.DataFrame({"hazard": swift[0].swift_hazard, "product": swift[1].swift_product})
    methods = {"swift_mix": reference}
    for key in ("boost", "votes", "ensemble"):
        methods[key] = pd.DataFrame(index=query.index)
    with threadpool_limits(limits=4):
        for role, names, logits in fit_predict(train, query):
            methods["boost"][role] = names[logits.argmax(axis=1)]
            methods["votes"][role], methods["ensemble"][role] = combine(
                role, names, logits, swift, settings[role])
            np.savez_compressed(args.out / f"{role}.npz", labels=names.astype(str),
                                logits=logits, row_ids=query.index.to_numpy())
    combined = pd.concat([df.add_prefix(key + "_") for key, df in methods.items()], axis=1)
    combined.to_csv(args.out / "predictions.csv", index_label="row_id")
    gold = read_split(split, gold=True).loc[query.index, list(ROLES)]
    metrics = {"split": split, "n": len(gold)}
    if args.decoder:
        metrics["decoder"] = settings
    for key, pred in methods.items():
        correct = pred[list(ROLES)] == gold
        metrics[key] = dict(score(gold, pred), product_correct=int(correct["product"].sum()),
                            both_correct=int(correct.all(axis=1).sum()))
        print(key, metrics[key])
    for role in ROLES:
        before = reference[role] == gold[role]
        after = methods["ensemble"][role] == gold[role]
        metrics[role + "_changes"] = dict(fixed=int((~before & after).sum()),
                                          broken=int((before & ~after).sum()))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
