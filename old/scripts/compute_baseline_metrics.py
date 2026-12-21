#!/usr/bin/env python3
"""Метрики SemEval-2025 Task 9. Для полного словаря укажите --split valid или --split test.

Сравнивает предсказания с эталоном data/incidents_test.csv и печатает
официальные баллы ST1 и ST2 (формула — в README.md, раздел «Метрика»):

    score = (macro-F1(hazard) + macro-F1(product | hazard угадан верно)) / 2

Формат файла предсказаний (CSV, одна строка на отзыв):

    index,hazard-category,product-category,hazard,product

где index — значение безымянной первой колонки датасета.

Поиск файла предсказаний:
  1. путь из аргумента командной строки;
  2. predictions/llm_baseline_test.csv;
  3. все predictions/parts/*.csv (склеиваются в порядке имён).

Запуск:
    uv run python old/scripts/compute_baseline_metrics.py
    uv run python old/scripts/compute_baseline_metrics.py predictions/my.csv
    uv run python old/scripts/compute_baseline_metrics.py --per-class
"""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRUTH = ROOT / "data" / "incidents_test.csv"
DEFAULT_PRED = ROOT / "predictions" / "llm_baseline_test.csv"
PARTS_DIR = ROOT / "predictions" / "parts"
LABEL_COLS = ["hazard-category", "product-category", "hazard", "product"]


def find_pred_paths(argv):
    if argv:
        p = Path(argv[0])
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise SystemExit(f"Файл предсказаний не найден: {p}")
        return [p]
    if DEFAULT_PRED.exists():
        return [DEFAULT_PRED]
    parts = sorted(PARTS_DIR.glob("*.csv")) if PARTS_DIR.exists() else []
    if not parts:
        raise SystemExit(
            "Не найдено ни одного файла предсказаний.\n"
            f"Ожидался {DEFAULT_PRED} или CSV-файлы в {PARTS_DIR}"
        )
    return parts


def load_predictions(paths):
    rows = {}
    for p in paths:
        with open(p, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            need = ["index"] + LABEL_COLS
            missing = [c for c in need if c not in (reader.fieldnames or [])]
            if missing:
                raise SystemExit(f"В {p.name} не хватает колонок: {missing}")
            for r in reader:
                idx = int(r["index"])
                if idx in rows:
                    raise SystemExit(f"Дубль индекса {idx} (файл {p.name})")
                rows[idx] = {c: (r.get(c) or "").strip() for c in LABEL_COLS}
    return rows


def load_truth(path=TRUTH):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        idx_col = reader.fieldnames[0]  # безымянная первая колонка
        rows = {}
        for r in reader:
            idx = int(r[idx_col])
            rows[idx] = {c: (r.get(c) or "").strip() for c in LABEL_COLS}
    return rows


def macro_f1(pairs):
    """Macro-F1; семантика как у sklearn f1_score(average='macro', zero_division=0).

    Без sklearn считается вручную то же самое: среднее F1 по всем классам
    из объединения истинных и предсказанных меток.
    """
    if not pairs:
        return 0.0
    try:
        from sklearn.metrics import f1_score
        return float(f1_score([t for t, _ in pairs], [p for _, p in pairs],
                              average="macro", zero_division=0))
    except ImportError:
        pass
    labels = {t for t, _ in pairs} | {p for _, p in pairs}
    f1s = []
    for lab in labels:
        tp = sum(1 for t, p in pairs if t == lab and p == lab)
        fp = sum(1 for t, p in pairs if t != lab and p == lab)
        fn = sum(1 for t, p in pairs if t == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def per_class_f1(pairs):
    labels = sorted({t for t, _ in pairs} | {p for _, p in pairs})
    out = {}
    for lab in labels:
        tp = sum(1 for t, p in pairs if t == lab and p == lab)
        fp = sum(1 for t, p in pairs if t != lab and p == lab)
        fn = sum(1 for t, p in pairs if t == lab and p != lab)
        support = sum(1 for t, _ in pairs if t == lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[lab] = (2 * prec * rec / (prec + rec) if prec + rec else 0.0, support)
    return out


def coupled(rows, hz_t, hz_p, pr_t, pr_p):
    """Официальная метрика: hazard macro-F1 + product macro-F1 (только строки
    с верным hazard) / 2. Пустая выборка product-части даёт 0 (у организаторов
    в этом случае sklearn упал бы — нас это не должно останавливать)."""
    f1_h = macro_f1([(r[hz_t], r[hz_p]) for r in rows])
    ok = [r for r in rows if r[hz_p] == r[hz_t]]
    f1_p = macro_f1([(r[pr_t], r[pr_p]) for r in ok]) if ok else 0.0
    return (f1_h + f1_p) / 2.0, f1_h, f1_p, len(ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="?", type=Path)
    parser.add_argument("--split", choices=["valid", "test"],
                        help="Use llm_full_<split>.csv unless a file is specified")
    parser.add_argument("--per-class", action="store_true")
    args = parser.parse_args()
    verbose = args.per_class
    path = args.predictions
    if args.split and not path:
        path = ROOT / f"predictions/llm_full_{args.split}.csv"
    split = args.split or ("valid" if path and path.name == "llm_full_valid.csv" else "test")
    paths = find_pred_paths([path] if path else [])
    print(f"{split}: {', '.join(p.name for p in paths)}")
    pred = load_predictions(paths)
    truth = load_truth(ROOT / f"data/incidents_{split}.csv")

    common = sorted(set(pred) & set(truth))
    missing = sorted(set(truth) - set(pred))
    extra = sorted(set(pred) - set(truth))
    if not common:
        raise SystemExit("Нет ни одной общей строки — проверь колонку index.")

    rows = [{**{f"t_{c}": truth[i][c] for c in LABEL_COLS},
             **{f"p_{c}": pred[i][c] for c in LABEL_COLS}} for i in common]

    print(f"Эталонных строк: {len(truth)}, предсказаний: {len(pred)}, "
          f"сравнено: {len(common)}")
    if missing:
        tail = f" (всего {len(missing)})" if len(missing) > 20 else ""
        print(f"НЕТ предсказаний для индексов: {missing[:20]}...{tail}")
    if extra:
        tail = f" (всего {len(extra)})" if len(extra) > 20 else ""
        print(f"Лишние индексы (нет в {split}): {extra[:20]}...{tail}")
    print()

    stages = [
        ("ST1 (категории)", "hazard-category", "product-category"),
        ("ST2 (точные метки)", "hazard", "product"),
    ]
    for title, hz, pr in stages:
        score, f1_h, f1_p, n_ok = coupled(rows, f"t_{hz}", f"p_{hz}",
                                          f"t_{pr}", f"p_{pr}")
        n = len(rows)
        acc_h = sum(1 for r in rows if r[f"t_{hz}"] == r[f"p_{hz}"]) / n
        acc_p = sum(1 for r in rows if r[f"t_{pr}"] == r[f"p_{pr}"]) / n
        # справочно: то же, но без учёта регистра (у LLM шум в capitalization)
        f1_h_ci = macro_f1([(r[f"t_{hz}"].casefold(), r[f"p_{hz}"].casefold())
                            for r in rows])
        print(f"{title}:")
        print(f"  официальный score                = {score:.4f}")
        print(f"  macro-F1 hazard (exact)          = {f1_h:.4f}   "
              f"[справочно без регистра: {f1_h_ci:.4f}]")
        print(f"  точное совпадение hazard         = {acc_h:.2%}")
        print(f"  macro-F1 product (hazard верен) = {f1_p:.4f}   "
              f"(строк с верным hazard: {n_ok}/{n})")
        print(f"  точное совпадение product (всех) = {acc_p:.2%}")
        print()

    if verbose:
        for col in LABEL_COLS:
            pairs = [(r[f"t_{col}"], r[f"p_{col}"]) for r in rows]
            print(f"--- per-class F1: {col} ---")
            for lab, (f1, sup) in sorted(per_class_f1(pairs).items(),
                                         key=lambda kv: -kv[1][1]):
                print(f"  {lab:55s} support={sup:4d}  F1={f1:.3f}")
            print()


if __name__ == "__main__":
    main()
