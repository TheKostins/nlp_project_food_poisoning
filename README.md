# Food Hazard Detection

Проект по классификации текстов об инцидентах пищевой безопасности. Репозиторий
содержит датасет **SemEval-2025 Task 9: The Food Hazard Detection Challenge** —
короткие заголовки уведомлений об отзыве пищевых продуктов с сайтов официальных
агентств (FDA, FSIS, порталы ЕС и др.), размеченные вручную экспертами по
пищевой безопасности.

- Сайт задачи: https://food-hazard-detection-semeval-2025.github.io
- Статья: Randl, Pavlopoulos, Henriksson, Lindgren, Bakagianni (SemEval-2025)
- Лицензия датасета: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  Zenodo DOI [10.5281/zenodo.10820657](https://zenodo.org/doi/10.5281/zenodo.10820657)

## Задача

На вход подаётся `title` уведомления (или полный `text`). Нужно предсказать:

- **ST1 (категории):** `hazard-category` (10 значений, например `biological`,
  `allergens`, `foreign bodies`) и `product-category` (22 значения, например
  `meat, egg and dairy products`).
- **ST2 (векторы):** точные `hazard` (128 значений, например `salmonella`,
  `listeria monocytogenes`) и `product` (1022 значения в train, например
  `chicken`, `ice cream`) — слой объяснимости для ST1.

Метрика: среднее macro-F1 по меткам danger и product, где product F1 считается
только по строкам, у которых предсказанная категория danger совпала с истинной
(`hazards_pred == hazards_true`). Полностью верно ⇒ 1.0, danger верно а product
нет ⇒ 0.5, danger неверно ⇒ 0 независимо от product.

## Файлы

`data/` — скачаны как есть из репозитория
[организаторов](https://github.com/food-hazard-detection-semeval-2025/food-hazard-detection-semeval-2025.github.io/tree/main/data):

| Файл | Строк | Размер | Метки |
|---|---|---|---|
| `incidents_train.csv` | 5 082 | 12,9 МБ | полные |
| `incidents_valid.csv` | 565 | 1,4 МБ | полные |
| `incidents_test.csv` | 997 | 2,5 МБ | полные |

Всего 6 644 строки, английский, 1994–2022, 9 стран. Заголовки короткие:
мин 5, сред 88, макс 277 символов.

## Схема

Во всех трёх CSV одинаковые колонки:

| Колонка | Тип | Описание |
|---|---|---|
| *(без имени)* | int | индекс строки; убирать при загрузке (`pandas: index_col=0`) |
| `year`, `month`, `day` | int | дата уведомления |
| `country` | str | код страны (`us`, `ca`, …) |
| `title` | str | заголовок уведомления (основной вход) |
| `text` | str | полный текст уведомления (дополнительный вход) |
| `hazard-category` | str | метка ST1, 10 классов |
| `product-category` | str | метка ST1, 22 класса |
| `hazard` | str | метка ST2, 128 значений в train |
| `product` | str | метка ST2, 1022 значения в train |

Замечания:

- Классы сильно несбалансированы: в train доминируют `allergens` (1 854) и
  `biological` (1 741); длинный хвост значений hazard/product и усложняет ST2.
- Словари меток различаются по сплитам (train: 128 hazard / 1022 product;
  объединение всех трёх файлов: 128 / 1142) — словарь меток строить по
  объединению, а не по одному файлу.
- В `text` есть переводы строк и кавычки — парсить нормальным CSV-парсером,
  а не `split(',')`.

## Цитирование

```bibtex
@inproceedings{randl-etal-2025-semeval,
    title = "{S}em{E}val-2025 Task 9: The Food Hazard Detection Challenge",
    author = "Randl, Korbinian and Pavlopoulos, John and Henriksson, Aron
              and Lindgren, Tony and Bakagianni, Juli",
    booktitle = "Proceedings of the 19th International Workshop on Semantic
                 Evaluation (SemEval-2025)",
    year = "2025",
    month = jul,
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.semeval-1.325/",
    pages = "2523--2534"
}
```