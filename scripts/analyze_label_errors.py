"""Frequency analysis for the full-vocabulary test run. Uses exact label strings."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from compute_baseline_metrics import ROOT, LABEL_COLS, load_predictions, load_truth

BANDS = ("OOS", "1-5", "6-20", "21+")


def band(n):
    return BANDS[0 if n == 0 else 1 if n <= 5 else 2 if n <= 20 else 3]


def metrics(tp, predicted, gold):
    return dict(correct=tp, predicted=predicted, gold=gold,
                precision=tp / predicted if predicted else None,
                recall=tp / gold if gold else None,
                micro_f1=2 * tp / (predicted + gold) if predicted + gold else None)


def summarize(scope, pairs, freq, classes, groups):
    gold = Counter(t for t, p in pairs)
    predicted = Counter(p for t, p in pairs)
    correct = Counter(t for t, p in pairs if t == p)
    labels = sorted(gold.keys() | predicted.keys())
    scores = {}
    for label in labels:
        m = metrics(correct[label], predicted[label], gold[label])
        scores[label] = m.pop("micro_f1")
        classes.append(dict(scope=scope, label=label, frequency=freq[label],
                            band=band(freq[label]), **m, f1=scores[label]))
    for name in (*BANDS, "all"):
        subset = [x for x in labels if name == "all" or band(freq[x]) == name]
        if not subset:
            continue
        tp, np, ng = (sum(c[x] for x in subset) for c in (correct, predicted, gold))
        # Keep all cross-band FP/FN. Merely predicting the right band is a separate task.
        hits = sum(band(freq[t]) == band(freq[p]) == name for t, p in pairs)
        detection = metrics(hits, np, ng) if name != "all" else {}
        macro = sum(scores[x] for x in subset) / len(subset)
        groups.append(dict(scope=scope, band=name, labels=len(subset),
                           **metrics(tp, np, ng), macro_f1=macro,
                           band_hits=hits if name != "all" else None,
                           band_precision=detection.get("precision"),
                           band_recall=detection.get("recall"),
                           band_f1=detection.get("micro_f1"),
                           predicted_only=sum(not gold[x] for x in subset),
                           missed_labels=sum(not predicted[x] for x in subset)))
        print(scope, name, len(subset), tp, np, ng, round(macro, 5), hits,
              groups[-1]["predicted_only"], groups[-1]["missed_labels"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "predictions/llm_full_test.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/llm_full_test")
    args = parser.parse_args()
    pred = load_predictions([args.predictions])
    truth = load_truth()
    if truth.keys() != pred.keys():
        raise SystemExit("Expected exactly the test indices")
    with (ROOT / "data/incidents_test.csv").open(encoding="utf-8-sig", newline="") as f:
        titles = {int(r[""]): r["title"] for r in csv.DictReader(f)}
    reference = []
    for split in ("train", "valid"):
        reference.extend(load_truth(ROOT / f"data/incidents_{split}.csv").values())
    groups, classes, errors = [], [], []
    print("scope band labels correct predicted gold macro_f1 band_hits pred_only gold_only")
    for key in LABEL_COLS:
        freq = Counter(r[key] for r in reference)
        pairs = {i: (r[key], pred[i][key]) for i, r in truth.items()}
        summarize(key, list(pairs.values()), freq, classes, groups)
        if key.startswith("product"):
            hazard = key.replace("product", "hazard")
            filtered = [pair for i, pair in pairs.items() if truth[i][hazard] == pred[i][hazard]]
            summarize(key + "_given_correct_hazard", filtered, freq, classes, groups)
        for i, (t, p) in pairs.items():
            if t != p:
                errors.append(dict(index=i, field=key, gold=t, predicted=p,
                                   gold_freq=freq[t], pred_freq=freq[p],
                                   gold_band=band(freq[t]), pred_band=band(freq[p]),
                                   hazard_correct=truth[i]["hazard"] == pred[i]["hazard"],
                                   product_category_correct=truth[i]["product-category"] == pred[i]["product-category"],
                                   title=titles[i]))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, records in (("groups", groups), ("classes", classes), ("errors", errors)):
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            if records:
                writer = csv.DictWriter(f, records[0].keys())
                writer.writeheader()
                writer.writerows(records)


if __name__ == "__main__":
    main()
