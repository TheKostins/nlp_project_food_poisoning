"""Baseline для SemEval-2025 Task 9: TF-IDF + логистическая регрессия.

Предсказывает hazard-category / product-category (ST1) и точные hazard / product
(ST2) из конкатенации title и text. Метрика — официальная: среднее macro-F1 по
hazard и product, где product-F1 считается только на строках с верно угаданной
hazard (ошибка hazard обнуляет вклад product).

Перед оценкой из eval-сплита убираются строки, дублирующие train (утечка);
покрытые/непокрытые метки выводятся отдельно (closed-world проблема ST2).

Запуск (из корня репозитория): uv run baselines/tf-idf/baseline.py [--splits valid test]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TASKS = {
    "ST1": {"hazard": "hazard-category", "product": "product-category"},
    "ST2": {"hazard": "hazard", "product": "product"},
}


def load(split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"incidents_{split}.csv", index_col=0)
    df["input"] = df["title"].fillna("") + "\n" + df["text"].fillna("")
    return df


def drop_train_overlap(train: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    keys = set(zip(train["title"], train["text"]))
    keep = pd.Series(
        [(t, x) not in keys for t, x in zip(df["title"], df["text"])], index=df.index
    )
    return df[keep]


def compute_score(h_true, h_pred, p_true, p_pred):
    f1_h = f1_score(h_true, h_pred, average="macro")
    keep = h_pred == h_true
    f1_p = f1_score(p_true[keep], p_pred[keep], average="macro") if keep.any() else 0.0
    return (f1_h + f1_p) / 2, f1_h, f1_p


def main() -> None:
    ap = argparse.ArgumentParser(description="TF-IDF + LR baseline (SemEval-2025 Task 9)")
    ap.add_argument("--splits", nargs="+", default=["valid", "test"], choices=["valid", "test"])
    args = ap.parse_args()

    train = load("train")
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(train["input"])

    # OneVsRest + liblinear: разреженные веса на класс. Мультиклассовые солверы
    # (lbfgs/newton-cd) держат плотную матрицу n_classes x n_features: для
    # product (1022 x 86k) это десятки ГБ и SIGBUS. liblinear удалён в
    # sklearn 1.12 — версия запинена в pyproject.
    models = {}
    for cols in TASKS.values():
        for col in cols.values():
            clf = OneVsRestClassifier(
                LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000)
            )
            clf.fit(x_train, train[col])
            models[col] = clf
    print(f"features: {len(vectorizer.get_feature_names_out())} (title+text, 1-2 grams, min_df=2)")

    for split in args.splits:
        raw = load(split)
        df = drop_train_overlap(train, raw)
        x = vectorizer.transform(df["input"])
        parts = []
        for task, cols in TASKS.items():
            preds = {role: models[col].predict(x) for role, col in cols.items()}
            score, f1_h, f1_p = compute_score(
                df[cols["hazard"]], preds["hazard"],
                df[cols["product"]], preds["product"],
            )
            parts.append(f"{task}={score:.3f} (haz={f1_h:.3f} prod={f1_p:.3f})")
        cov = " ".join(
            f"{col}={df[col].isin(list(train[col])).mean():.2f}" for col in ("hazard", "product")
        )
        print(f"{split}: n={len(df)} (-{len(raw) - len(df)} dups)  {'  '.join(parts)}  coverage: {cov}")


if __name__ == "__main__":
    main()