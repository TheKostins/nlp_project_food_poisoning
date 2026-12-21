"""Cross-fitted lexical classifiers and document retrieval."""
import html
import re
import warnings

import bm25s
import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from st1_common import ROOT, REV, N, fingerprint, indices, read, save, dump


def dense_cache(train, valid, query, test):
    base = ROOT / "runs/giga/valid/dense.npz"
    with np.load(base) as f:
        if (f["signature"].item() != fingerprint([train, valid]) or
                f["revision"].item() != REV or f["length"].item() != 128):
            raise ValueError(f"Frozen Giga cache does not match train and valid: {base}")
        vectors = dict(zip(f["uids"].tolist(), f["vectors"], strict=True))
    if test:
        path = ROOT / "runs/tuned_mix/test"
        cfg = read(path / "config.json")
        digest = fingerprint([[r["uid"], r["title"] + "\n" + " ".join(r["text"].split())[:480],
                               r["text"]] for r in query])
        if (cfg["test"] != digest or cfg["source"]["signature"] != fingerprint([train, valid, 5])
                or cfg["giga"]["length"] != 128 or cfg["files"][str(base)] != base.stat().st_mtime_ns):
            raise ValueError("Frozen test cache differs from the train encoder or data")
        with np.load(path / "test_vectors.npz") as f:
            if f["uids"].tolist() != [r["uid"] for r in query]:
                raise ValueError("Unexpected test order")
            vectors.update(zip(f["uids"].tolist(), f["vectors"], strict=True))
    return np.stack([vectors[r["uid"]] for r in train + query])


def lexical(path, records, tr, ix, y, sizes, test):
    if test:
        vect, models = joblib.load(path)
    else:
        vect = [TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                dtype=np.float32),
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, dtype=np.float32)]
        models = []
    def matrix(idx, fit):
        parts = []
        for v, key in zip(vect, ("title", "text")):
            docs = [records[i][key] for i in idx]
            parts.append(v.fit_transform(docs) if fit else v.transform(docs))
        return hstack(parts, format="csr")
    if not test:
        x = matrix(tr, True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The solver 'liblinear' was deprecated", category=FutureWarning)
            for j in range(2):
                lr = LogisticRegression(solver="liblinear", C=3., class_weight="balanced",
                                        max_iter=400, random_state=42)
                models.append(OneVsRestClassifier(lr).fit(x, y[tr, j]))
        tmp = path.with_suffix(".tmp")
        joblib.dump((vect, models), tmp)
        tmp.replace(path)
    q = matrix(ix, False)
    result = {}
    for model, key, size in zip(models, ("h", "p"), sizes):
        z = np.full((len(ix), size), -1e4, dtype=np.float32)
        z[:, model.classes_] = model.decision_function(q)
        result[key] = z
    return result


def retrieve(tokens, vectors, tr, ix, y, sizes):
    def reciprocal(x, positive):
        top = min(len(tr), 100)
        idx = np.argsort(-x, axis=1, kind="stable")[:, :top]
        row = np.arange(len(ix))[:, None]
        score = np.zeros_like(x, dtype=np.float32)
        score[row, idx] = (1 / (10 + np.arange(1, top+1))) * ((x[row, idx] > 0) if positive else 1)
        return score

    rrf = reciprocal(vectors[ix] @ vectors[tr].T, False)
    for docs in tokens:
        index = bm25s.BM25()
        index.index([docs[i] for i in tr], show_progress=False)
        scores = np.stack([index.get_scores(list(dict.fromkeys(docs[i]))) for i in ix])
        rrf += reciprocal(scores, True)
    top = np.argsort(-rrf, axis=1, kind="stable")[:, :20]
    neighbors = tr[top]
    w = np.take_along_axis(rrf, top, axis=1)
    w /= w.sum(1, keepdims=True)
    result = dict(neighbors=neighbors, weights=w)
    for j, (k, n) in enumerate(zip(("h", "p"), sizes)):
        votes = np.eye(n, dtype=np.float32)[y[neighbors, j]]
        result[k+"_votes"] = (votes * w[:, :, None]).sum(1)
        result[k+"_rank"] = np.where(votes > 0, np.arange(1, 21)[None, :, None], 21).min(1)
    return result


def run(out, records, parts, y, names, vectors, test):
    sizes = list(map(len, names))
    tokens = [[re.findall(r"\w+", html.unescape(r[k]).casefold()) for r in records] for k in ("title", "text")]
    for fold in range(N):
        folder = out / f"fold{fold}"
        folder.mkdir(exist_ok=True)
        path = folder / ("cpu_test.npz" if test else "cpu.npz")
        if path.exists():
            print("CPU cached", fold, flush=True)
            continue
        tr, ix = indices(parts, fold, len(records)-len(parts), test)
        print("CPU", fold, "TF-IDF + LR", flush=True)
        arrays = lexical(folder/"lexical.joblib", records, tr, ix, y, sizes, test)
        print("CPU", fold, "BM25 + Giga", flush=True)
        arrays.update(retrieve(tokens, vectors, tr, ix, y, sizes))
        dump(path.with_suffix(".json"), {"queries": [records[i]["uid"] for i in ix],
                                         "neighbors": [[records[i]["uid"] for i in ids]
                                                       for ids in arrays["neighbors"]]})
        save(path, ix=ix, **arrays)
        print("CPU complete", fold, flush=True)
