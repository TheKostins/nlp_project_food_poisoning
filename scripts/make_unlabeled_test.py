#!/usr/bin/env python3
"""Создаёт файл тестовой выборки без правильных ответов (меток).

Читает data/incidents_<split>.csv (по умолчанию test), удаляет колонки-метки
(hazard-category, product-category, hazard, product) и записывает результат
в data/incidents_<split>_unlabeled.csv. Входные колонки (индекс, year, month,
day, country, title, text) сохраняются как есть. Исходный файл не изменяется.

Используется только стандартная библиотека: в CSV есть кавычки и переносы строк
внутри полей, поэтому нужен настоящий CSV-парсер (csv из stdlib его обеспечивает;
pandas не требуется).

Примеры:
    uv run python scripts/make_unlabeled_test.py
    uv run python scripts/make_unlabeled_test.py --split valid
    uv run python scripts/make_unlabeled_test.py --out C:/tmp/check.csv
"""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LABEL_COLS = ["hazard-category", "product-category", "hazard", "product"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Файл тестовой выборки без меток")
    ap.add_argument("--split", choices=["train", "valid", "test"], default="test",
                    help="какой сплит обрабатывать (по умолчанию: test)")
    ap.add_argument("--in", dest="inp", type=Path, default=None,
                    help="путь к исходному CSV (по умолчанию: data/incidents_<split>.csv)")
    ap.add_argument("--out", type=Path, default=None,
                    help="путь к результату (по умолчанию: data/incidents_<split>_unlabeled.csv)")
    args = ap.parse_args()

    inp = args.inp or DATA / f"incidents_{args.split}.csv"
    out = args.out or DATA / f"incidents_{args.split}_unlabeled.csv"

    if not inp.exists():
        raise SystemExit(f"Файл не найден: {inp}")
    if inp.resolve() == out.resolve():
        raise SystemExit(
            f"Путь результата совпадает с путём входа: {inp}\n"
            "Отказываюсь перезаписывать исходник с метками. Укажи другой путь через --out."
        )

    with open(inp, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"Пустой файл: {inp}")
        missing = [c for c in LABEL_COLS if c not in reader.fieldnames]
        if missing:
            raise SystemExit(f"В {inp.name} не найдены колонки-метки: {missing}")
        keep = [c for c in reader.fieldnames if c not in LABEL_COLS]
        rows = list(reader)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        # lineterminator="\n" — как в исходном файле (LF), а не дефолтные CRLF модуля csv
        writer = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Источник (без изменений): {inp}")
    print(f"Результат:                {out}")
    print(f"Строк:                    {len(rows)}")
    print(f"Удалены колонки-метки: {', '.join(LABEL_COLS)}")
    print(f"Оставлены колонки:     {keep}")


if __name__ == "__main__":
    main()