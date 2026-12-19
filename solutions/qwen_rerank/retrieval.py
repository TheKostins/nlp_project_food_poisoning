"""ST2 retrieval. All fitted features and label inventories come from train."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

DATA = Path(__file__).resolve().parents[2] / "data"
ROLES = ("product", "hazard")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_split(split, gold=False):
    columns = ["title", "text"] + (list(ROLES) if gold else [])
    return pd.read_csv(DATA / f"incidents_{split}.csv", usecols=columns, keep_default_na=False)


def inputs(frame):
    return frame.title + "\n" + frame.text


def by_product(similarity, groups, count):
    """Max similarity to any training incident for each product."""
    result = np.full((count, len(similarity)), -np.inf, dtype=np.float32)
    np.maximum.at(result, groups, similarity.T)
    return result.T


def product_scores(train, query, labels, groups):
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    titles = tf.fit_transform(train.title)
    queries = tf.transform(query.title)
    names = (queries @ tf.transform(labels).T).toarray()
    neighbors = by_product((queries @ titles.T).toarray(), groups, len(labels))
    return names.astype(np.float32), neighbors


def hazard_scores(train, query):
    tf = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2))
    clf = OneVsRestClassifier(LogisticRegression(
        solver="liblinear", class_weight="balanced", max_iter=2000, random_state=42
    ))
    clf.fit(tf.fit_transform(inputs(train)), train.hazard)
    scores = clf.decision_function(tf.transform(inputs(query)))
    if scores.ndim == 1:  # binary fixtures
        scores = np.column_stack((-scores, scores))
    return clf.classes_.tolist(), scores.astype(np.float32)


def prepare(cache, split, keep_overlap):
    cache.mkdir(parents=True, exist_ok=False)
    train = read_split("train", gold=True)
    query = read_split(split)
    total = len(query)
    if not keep_overlap:
        keys = set(zip(train.title, train.text))
        query = query.loc[[(t, x) not in keys for t, x in zip(query.title, query.text)]]
    products, groups = np.unique(train["product"], return_inverse=True)
    names, neighbors = product_scores(train, query, products, groups)
    hazards, margins = hazard_scores(train, query)
    np.savez_compressed(cache / "scores.npz", names=names, neighbors=neighbors, margins=margins)
    query.to_json(cache / "inputs.jsonl", orient="records", lines=True, force_ascii=False)
    meta = {
        "split": split, "keep_overlap": keep_overlap, "excluded": total - len(query),
        "row_ids": query.index.tolist(), "product": products.tolist(), "hazard": hazards,
        "sha256": {s: digest(DATA / f"incidents_{s}.csv") for s in ("train", split)},
    }
    (cache / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"{cache}: {len(query)} rows, {total - len(query)} excluded")


def dense(cache, model):
    """Optional second-stage retrieval features. Requires sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    if digest(DATA / "incidents_train.csv") != meta["sha256"]["train"]:
        raise ValueError("Train changed since prepare")
    train = read_split("train", gold=True)
    queries = [json.loads(line)["title"] for line in (cache / "inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    labels, groups = np.unique(train["product"], return_inverse=True)
    if labels.tolist() != meta["product"]:
        raise ValueError("Product inventory mismatch")
    path = cache / "dense.npz"
    if path.exists():
        raise FileExistsError(path)
    encoder = SentenceTransformer(model)

    def encode(texts):
        return encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    q = encode(queries)
    t = encode(train.title.tolist())
    p = encode(labels.tolist())
    np.savez_compressed(cache / "dense.tmp.npz", model=model, query=q, train=t, labels=p,
                        names=q @ p.T, neighbors=by_product(q @ t.T, groups, len(labels)))
    (cache / "dense.tmp.npz").replace(path)
