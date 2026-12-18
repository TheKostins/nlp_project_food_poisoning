# Food hazard detection

Class project on text classification of food-safety incidents. The repository
ships the dataset used by **SemEval-2025 Task 9: The Food Hazard Detection
Challenge** — short recall titles from official food agency sites (FDA, FSIS,
EU portals, …), manually labeled by food-science experts.

- Task site: https://food-hazard-detection-semeval-2025.github.io
- Paper: Randl, Pavlopoulos, Henriksson, Lindgren, Bakagianni (SemEval-2025)
- Dataset license: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  Zenodo DOI [10.5281/zenodo.10820657](https://zenodo.org/doi/10.5281/zenodo.10820657)

## Task

Input is a recall `title` (or full `text`). Predict:

- **ST1 (categories):** `hazard-category` (10 values, e.g. `biological`,
  `allergens`, `foreign bodies`) and `product-category` (22 values, e.g.
  `meat, egg and dairy products`).
- **ST2 (vectors):** the exact `hazard` (128 values, e.g. `salmonella`,
  `listeria monocytogenes`) and `product` (1022 values in train, e.g.
  `chicken`, `ice cream`) — intended as an explainability layer for ST1.

Metric: mean of macro-F1 over hazard labels and product labels, where product
F1 is computed only on rows whose predicted hazard category matches the truth
(`hazards_pred == hazards_true`). Fully correct ⇒ 1.0, hazard correct but
products wrong ⇒ 0.5, hazard wrong ⇒ 0.

## Files

`data/`, downloaded verbatim from the organizers'
[GitHub repo](https://github.com/food-hazard-detection-semeval-2025/food-hazard-detection-semeval-2025.github.io/tree/main/data):

| File | Rows | Size | Labels |
|---|---|---|---|
| `incidents_train.csv` | 5,082 | 12.9 MB | full |
| `incidents_valid.csv` | 565 | 1.4 MB | full |
| `incidents_test.csv` | 997 | 2.5 MB | full |

Total 6,644 rows, English, years 1994–2022, 9 countries. Titles are short:
min 5, avg 88, max 277 characters.

## Schema

All three CSVs share the same columns:

| Column | Type | Description |
|---|---|---|
| *(unnamed)* | int | row index; drop on load (`pandas: index_col=0`) |
| `year`, `month`, `day` | int | recall date |
| `country` | str | reporting country code (`us`, `ca`, …) |
| `title` | str | recall headline (primary input) |
| `text` | str | full recall body (optional input) |
| `hazard-category` | str | ST1 label, 10 classes |
| `product-category` | str | ST1 label, 22 classes |
| `hazard` | str | ST2 label, 128 values in train |
| `product` | str | ST2 label, 1022 values in train |

Notes:

- Classes are heavily imbalanced: in train, `allergens` (1,854) and
  `biological` (1,741) dominate; the long tail of hazard/product values is
  what makes ST2 hard.
- Label vocabularies differ per split (train: 128 hazards / 1022 products;
  union across all three files: 128 / 1142) — build the label vocabulary
  from the union, not from a single file.
- `text` contains newlines and embedded quotes; use a real CSV parser, not
  `split(',')`.

## Citation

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