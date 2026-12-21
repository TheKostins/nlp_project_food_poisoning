"""Calibrate ensemble_v1 and TextCNN decoders on valid with held-label diagnostics."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from learned_rank import DECODER_DEFAULTS, add_votes, select
from listwise_eval import RESULTS, summarize, variants
from pipeline import ROOT, score
from retrieval import ROLES, read_split

MODELS = ("boost", "boost_bm25", "cnn_bm25", "blend_cnn_bm25")
SYSTEMS = {m: (m, m) for m in MODELS} | {
    "cnn_hazard": ("cnn_bm25", "boost"),
    "bm25_hazard": ("boost_bm25", "boost"),
}


def grid(role):
    # Prefer the original decoder on exact ties, then argmax.
    original = DECODER_DEFAULTS[role]
    yield original
    yield dict(temperature=1, alpha=0, penalty=0)
    for t, a, p in product((1, 1.5, 2, 2.5), (0.25, 0.5, 0.75, 1), (0, 0.2, 0.38)):
        params = dict(temperature=t, alpha=a, penalty=p)
        if params != original:
            yield params


def build_grid(run, out):
    """Use the whole unlabelled valid batch for all decoder calls, as in ensemble_v1."""
    reference = pd.read_csv(run / "predictions.csv", index_col="row_id", keep_default_na=False)
    swift = [pd.read_csv(RESULTS / name / "predictions.csv", index_col="row_id", keep_default_na=False)
             for name in ("lex50", "lex50_bm25_3")]
    if not all(df.index.equals(reference.index) for df in swift):
        raise ValueError("Swift IDs differ from listwise run")
    out.mkdir(parents=True, exist_ok=False)
    for role in ROLES:
        with np.load(run / f"{role}.npz") as cache:
            data = dict(cache)
        np.testing.assert_array_equal(data["valid_rows"], reference.index)
        names, ids = data["names"], data["ids"][len(data["y"]):]
        predictions = {}
        for mode, logits in variants(run, role, data):
            if mode not in MODELS:
                continue
            full = np.full((len(ids), len(names)), -np.inf)
            np.put_along_axis(full, ids, logits, axis=1)
            fused = add_votes(role, names, full, swift)
            choices = np.stack([select(fused, **cfg) for cfg in grid(role)])
            for pos, stage in enumerate(("ensemble", "votes")):
                np.testing.assert_array_equal(names[choices[pos]], reference[f"{mode}_{stage}_{role}"])
            predictions[mode] = choices
            print(role, mode, len(choices), "settings", flush=True)
        np.savez_compressed(out / f"{role}.npz", names=names, rows=data["valid_rows"], **predictions)
    (out / "grid.json").write_text(json.dumps({r: list(grid(r)) for r in ROLES}, indent=2) + "\n")


def macro_scores(target, candidates):
    """Match sklearn macro F1 over the union of true and predicted labels per setting."""
    if len(target) == 0:
        return np.zeros(len(candidates))
    width = max(target.max(), candidates.max()) + 1
    offset = np.arange(len(candidates))[:, None] * width
    indices = candidates + offset
    size = int(width * len(candidates))
    count = np.bincount(indices.ravel(), minlength=size).reshape(-1, width)
    count += np.bincount(target, minlength=width)
    tp = np.bincount(indices[candidates == target], minlength=size).reshape(-1, width)
    return (2 * tp / np.maximum(count, 1)).sum(axis=1) / (count > 0).sum(axis=1)


def tune(truth, preds, train):
    # No held-out targets in either selection. All predictions already exist.
    h = int(macro_scores(truth["hazard"][train], preds["hazard"][:, train]).argmax())
    eligible = train[preds["hazard"][h, train] == truth["hazard"][train]]
    p = int(macro_scores(truth["product"][eligible], preds["product"][:, eligible]).argmax())
    return {"hazard": h, "product": p}


def cross_fit(truth, preds, seed):
    held = {r: np.full_like(truth[r], -1) for r in ROLES}
    selected = []
    for train, valid in KFold(5, shuffle=True, random_state=seed).split(truth["hazard"]):
        params = tune(truth, preds, train)
        selected.append(params)
        for role in ROLES:
            held[role][valid] = preds[role][params[role], valid]
    return held, selected


def evaluate(out):
    settings = json.loads((out / "grid.json").read_text())
    reference = pd.read_csv(RESULTS / "ensemble_v1/predictions.csv", index_col="row_id",
                            keep_default_na=False)
    baseline = reference[["ensemble_" + r for r in ROLES]].rename(columns=lambda c: c[9:])
    gold = read_split("valid", gold=True).loc[baseline.index, list(ROLES)]
    grids, labels, truth = {}, {}, {}
    for r in ROLES:
        with np.load(out / f"{r}.npz") as cache:
            np.testing.assert_array_equal(cache["rows"], gold.index)
            grids[r] = {m: cache[m] for m in MODELS}
            labels[r] = cache["names"]
        # Keep distinct unseen gold classes in the denominator of macro F1.
        extras = np.setdiff1d(gold[r].unique(), labels[r])
        truth[r] = pd.Index(np.concatenate([labels[r], extras])).get_indexer(gold[r])
        np.testing.assert_array_equal(labels[r][grids[r]["boost"][0]], baseline[r])

    def frame(indices):
        return pd.DataFrame({r: labels[r][indices[r]] for r in ROLES}, index=gold.index)

    metrics, outputs = {}, {}
    for name, (h, p) in SYSTEMS.items():
        preds = {"hazard": grids["hazard"][h], "product": grids["product"][p]}
        params = tune(truth, preds, np.arange(len(gold)))
        old = frame({r: preds[r][0] for r in ROLES})
        new = frame({r: preds[r][params[r]] for r in ROLES})
        outputs[name] = new
        repeats = []
        for seed in range(42, 52):
            held, selected = cross_fit(truth, preds, seed)
            oof = frame(held)
            repeats.append(dict(seed=seed, grid_indices=selected, **score(gold, oof)))
        st2 = np.array([s["st2"] for s in repeats])
        values = dict(models=dict(hazard=h, product=p),
                      settings={r: settings[r][params[r]] for r in ROLES},
                      original=score(gold, old), calibrated=summarize(gold, new, baseline),
                      changes_from_original=summarize(gold, new, old),
                      cv_mean=float(st2.mean()), cv_min=float(st2.min()), cv_max=float(st2.max()),
                      cv_repeats=repeats)
        metrics[name] = values
        print(name, values["settings"], flush=True)
        print(values["calibrated"])
        print("original %.5f tuned %.5f cross-fit %.5f [%.5f, %.5f]" % (
            values["original"]["st2"], values["calibrated"]["st2"], st2.mean(), st2.min(), st2.max()))
    (out / "metrics.json").write_text(json.dumps(dict(split="valid", n=len(gold), systems=metrics),
                                                 indent=2) + "\n")
    pd.concat([df.add_prefix(key + "_") for key, df in outputs.items()], axis=1).to_csv(
        out / "predictions.csv", index_label="row_id")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/listwise_v1")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/decoder_v1")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if not args.evaluate_only:
            build_grid(args.run, args.out)
        evaluate(args.out)
