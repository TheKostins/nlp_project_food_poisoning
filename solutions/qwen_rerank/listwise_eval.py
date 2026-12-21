"""Compare listwise variants with ensemble_v1 on the same validation IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from learned_rank import combine
from pipeline import ROOT, score
from retrieval import ROLES, read_split

RESULTS = Path(__file__).parent / "results"


def boost(x, y):
    # Match the order of the four train folds in learned_rank.fit_predict.
    folds = KFold(4, shuffle=True, random_state=42)
    order = np.concatenate([va for _, va in folds.split(y)])
    model = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=15, learning_rate=0.08,
                                           l2_regularization=1.0, early_stopping=False, random_state=42)
    model.fit(x[order].reshape(-1, x.shape[-1]), y[order].ravel())
    valid = x[len(y):]
    return model.decision_function(valid.reshape(-1, x.shape[-1])).reshape(valid.shape[:2])


def margin(logits):
    # Unlabelled batch statistic to put CE and binary logits on comparable scales.
    top = np.sort(logits, axis=-1)[..., -2:]
    return np.maximum((top[..., 1] - top[..., 0]).mean(), 1e-8)


def variants(run, role, data):
    x, y = data["x"], data["y"]
    base = boost(x, y)
    yield "boost", base
    yield "boost_bm25", boost(np.concatenate([x, data["bm"]], axis=2), y)
    for mode in ("list", "list_bm25", "cnn", "cnn_bm25"):
        with np.load(run / f"{mode}_{role}.npz") as cache:
            raw = cache["logits"].astype(float)
            seeds = cache["seeds"]
        mean = raw.mean(axis=0)
        neural = mean * (margin(base) / margin(mean))
        yield mode, neural
        yield "blend_" + mode, (base + neural) / 2
        if mode == "cnn_bm25":
            for seed, z in zip(seeds, raw, strict=True):
                yield f"{mode}_{seed}", z * (margin(base) / margin(z))


def predictions(run, swift):
    index = swift[0].index
    frames = {}
    for role in ROLES:
        with np.load(run / f"{role}.npz") as cache:
            data = dict(cache)
        np.testing.assert_array_equal(data["valid_rows"], index)
        names, ids = data["names"], data["ids"][len(data["y"]):]
        for mode, logits in variants(run, role, data):
            full = np.full((len(index), len(names)), -np.inf)
            np.put_along_axis(full, ids, logits, axis=1)
            votes, final = combine(role, names, full, swift)
            for stage, choices in [("raw", names[full.argmax(axis=1)]), ("votes", votes),
                                   ("ensemble", final)]:
                key = (mode, stage)
                if key not in frames:
                    frames[key] = pd.DataFrame(index=index)
                frames[key][role] = choices
    return frames


def hybrids(frames):
    """Exploratory role swaps after comparing the full pipelines."""
    for (mode, stage), frame in frames.items():
        if stage != "ensemble":
            continue
        if mode not in {"boost", "boost_bm25", "blend_cnn_bm25"} and not mode.startswith("cnn_bm25"):
            continue
        for product, key in [("boost", ("boost", "ensemble")), ("cnn_bm25", ("cnn_bm25", "votes"))]:
            yield f"h_{mode}__p_{product}", frames[key].assign(hazard=frame.hazard)


def summarize(gold, pred, baseline):
    correct = pred == gold
    values = dict(score(gold, pred), product_correct=int(correct["product"].sum()),
                  both_correct=int(correct.all(axis=1).sum()))
    for role in ROLES:
        before = baseline[role] == gold[role]
        now = correct[role]
        values[role + "_changes"] = dict(fixed=int((~before & now).sum()),
                                         broken=int((before & ~now).sum()))
    return values


def evaluate(run):
    def load(name):
        return pd.read_csv(RESULTS / name / "predictions.csv", index_col="row_id", keep_default_na=False)

    reference = load("ensemble_v1")
    swift = [load(s) for s in ("lex50", "lex50_bm25_3")]
    if not all(df.index.equals(reference.index) for df in swift):
        raise ValueError("Swift validation ID mismatch")
    frames = predictions(run, swift)
    for stage, prefix in [("raw", "boost"), ("votes", "votes"), ("ensemble", "ensemble")]:
        for role in ROLES:
            if not frames["boost", stage][role].equals(reference[f"{prefix}_{role}"]):
                raise ValueError(f"Could not reproduce ensemble_v1 for {stage} {role}")
    baseline = frames["boost", "ensemble"]
    gold = read_split("valid", gold=True).loc[reference.index, list(ROLES)]
    metrics = {}
    print("model                     raw    votes    final   H-F1   P-cond P-all")
    for (mode, stage), pred in frames.items():
        values = summarize(gold, pred, baseline)
        group = metrics.setdefault(mode, {})
        group[stage] = values
        if stage == "ensemble":
            print(f"{mode:24}", *(f"{group[s]['st2']:.4f}" for s in ("raw", "votes", "ensemble")),
                  *(f"{values[k]:.4f}" for k in ("hazard_f1", "product_f1_conditional", "product_f1_all")))
    swaps = {key: summarize(gold, df, baseline) for key, df in hybrids(frames)}
    for key, values in swaps.items():
        print(f"{key:38} {values['st2']:.5f}")
    output = dict(split="valid", n=len(gold), models=metrics, hybrids=swaps)
    (run / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    pd.concat([df.add_prefix(f"{m}_{s}_") for (m, s), df in frames.items()], axis=1).to_csv(
        run / "predictions.csv", index_label="row_id")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "listwise_v1")
    with threadpool_limits(limits=4):
        evaluate(parser.parse_args().run)
