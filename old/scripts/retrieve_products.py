"""Retrieve one annotated recall per candidate product. Run directly to measure validation coverage."""
import csv
import html
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parents[2] / "data"


def read(split):
    with (DATA / f"incidents_{split}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clean(text):
    return " ".join(re.findall(r"[^\W\d_]+", html.unescape(text).casefold()))


def rank_products(reference, queries, compare=False):
    """Score train rows by text and label overlap, then keep the best row per label."""
    def title(row):
        return clean(row["title"])

    def body(row):
        return clean(row["text"][:900])

    titles = [title(r) for r in reference]
    labels = [clean(r["product"]) for r in reference]
    bodies = [body(r) for r in reference]
    qt = [title(r) for r in queries]
    qb = [body(r) for r in queries]
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32,
                           sublinear_tf=True).fit(titles + sorted(set(labels)))
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
    docs = word.fit_transform(bodies)
    q = char.transform(qt)
    title_sim = (q @ char.transform(titles).T).toarray()
    body_sim = (word.transform(qb) @ docs.T).toarray()
    label_sim = ((q + 0.5 * char.transform(qb)) @ char.transform(labels).T).toarray()
    for i in range(len(queries)):
        # Exclude duplicate notices even when two splits share a recall.
        dup = [j for j, t in enumerate(titles)
               if (qt[i] == t and queries[i]["text"].strip() == reference[j]["text"].strip())
               or (qb[i] and qb[i] == bodies[j] and len(qb[i]) > 100)]
        base = title_sim[i] + body_sim[i]
        scores = {"hybrid": base + label_sim[i]}
        if compare:
            scores.update(title=title_sim[i], notice=base)
        rankings = {}
        for method, score in scores.items():
            score[dup] = -1
            best = {}
            for j in np.argsort(-score, kind="stable"):
                if score[j] <= 0 or len(best) >= 20:
                    break
                row = reference[j]
                best.setdefault(row["product"], row)
            rankings[method] = best
        yield rankings


def add_examples(rows, split, k):
    reference = read("train")
    if split == "test":
        reference.extend(read("valid"))
    for row, result in zip(rows, rank_products(reference, rows), strict=True):
        examples = []
        for item in list(result["hybrid"].values())[:k]:
            title = " ".join(item["title"].split())
            if len(title) < 40:
                title += " " + " ".join(item["text"].split())[:160]
            examples.append([title[:280], item["product-category"], item["product"]])
        row["examples"] = examples


def evaluate():
    reference, valid = read("train"), read("valid")
    counts = Counter(r["product"] for r in reference)
    results = list(rank_products(reference, valid, compare=True))
    for name, mask in [
        ("all", lambda n: True), ("OOS", lambda n: n == 0),
        ("rare", lambda n: 1 <= n <= 5), ("medium", lambda n: 6 <= n <= 20),
        ("frequent", lambda n: n > 20),
    ]:
        ids = [i for i, r in enumerate(valid) if mask(counts[r["product"]])]
        print(name, len(ids), "hits @1 @5 @10 @20")
        for method in ("title", "notice", "hybrid"):
            ranks = [list(results[i][method]) for i in ids]
            print(method, [sum(valid[i]["product"] in labels[:k]
                               for i, labels in zip(ids, ranks)) for k in (1, 5, 10, 20)])


if __name__ == "__main__":
    evaluate()
