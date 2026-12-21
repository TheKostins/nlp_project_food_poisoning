"""Independent CPU alternative to the cached logistic heads on identical TF-IDF features."""
import joblib
import numpy as np
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR

from st1_common import N, dump, indices, metrics, save, targets


def features(vect, records, ix):
    return hstack([v.transform([records[i][key] for i in ix])
                   for v, key in zip(vect, ("title", "text"))], format="csr")


def fit_heads(kernel, y, sizes):
    # Reuse one Gram matrix across all binary regression targets in the fold.
    def one(j, c):
        positive = y[:, j] == c
        n = int(positive.sum())
        if n == 0:
            return None
        weights = np.where(positive, min(20., np.sqrt((len(y)-n)/n)), 1.)
        model = SVR(kernel="precomputed", C=3., epsilon=.1, cache_size=128)
        return model.fit(kernel, np.where(positive, 1., -1.), sample_weight=weights)
    return [joblib.Parallel(n_jobs=4, prefer="threads")(
        joblib.delayed(one)(j, c) for c in range(n)) for j, n in enumerate(sizes)]


def run(out, train, query, parts, names, test=False):
    records = train + query
    y = targets(train, names)
    folder = out / "svr"
    folder.mkdir(exist_ok=True)
    for fold in range(N):
        src = out / f"fold{fold}"
        tr, ix = indices(parts, fold, len(query), test)
        output = src / ("svr_test.npz" if test else "svr.npz")
        if output.exists():
            print("SVR cached", fold, flush=True)
            continue
        print("SVR fold", fold, "train", len(tr), "predict", len(ix), flush=True)
        vect, _ = joblib.load(src / "lexical.joblib")
        x = features(vect, records, tr)
        path = src / "svr.joblib"
        if not path.exists():
            if test:
                raise FileNotFoundError(path)
            kernel = np.ascontiguousarray(rbf_kernel(x, gamma=.5), dtype=np.float64)
            models = fit_heads(kernel, y[tr], list(map(len, names)))
            del kernel
            tmp = path.with_suffix(".tmp")
            joblib.dump(models, tmp)
            tmp.replace(path)
        else:
            models = joblib.load(path)
        q = np.ascontiguousarray(rbf_kernel(features(vect, records, ix), x, gamma=.5), dtype=np.float64)
        scores = [np.column_stack([model.predict(q) if model is not None else np.full(len(ix), -1e4)
                                   for model in heads]) for heads in models]
        save(output, ix=ix, h=scores[0], p=scores[1])
        del q
    if test:
        return
    from st1_blend import collect, temperature
    summary = {}
    for method in ("lr", "svr"):
        valid_probs, oof_probs = [], []
        for j, key in enumerate(("h", "p")):
            z, q = collect(out, parts, len(query), 0, key, False, method)
            t = temperature(z, y[:, j], method)
            valid_probs.append(softmax(q/t, axis=2).mean(0))
            oof_probs.append(softmax(z/t, axis=1))
        summary[method] = dict(oof=metrics(y, oof_probs), valid=metrics(targets(query, names), valid_probs))
        print(method, summary[method], flush=True)
    dump(folder/"cpu_comparison.json", summary)
