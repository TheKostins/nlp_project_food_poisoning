# Baseline: TF-IDF + логистическая регрессия

Простейшая воспроизводимая линия для сравнения: предсказывает все четыре метки
задачи SemEval-2025 Task 9 из конкатенации `title` и `text`.

## Запуск

```bash
uv run baselines/tf-idf/baseline.py                # valid + test
uv run baselines/tf-idf/baseline.py --splits valid
```

Занимает ~2 минуты, пик памяти ~1 ГБ.

## Подход

- Признаки: TF-IDF по `title + "\n" + text`, 1–2 grams, `min_df=2`,
  `sublinear_tf` (86 546 фич на train).
- Модель: `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))`
  для каждой метки отдельно — `hazard-category`, `product-category` (ST1),
  `hazard`, `product` (ST2).
- Из eval-сплита удаляются строки, дублирующие train (valid −6, test −7) —
  иначе утечка.
- Метрика — официальная: `(macro-F1 hazard + macro-F1 product) / 2`, где
  product-F1 считается только на строках с верно угаданной hazard.

## Результаты

| Сплит | n | ST1 | ST2 | product coverage |
|---|---|---|---|---|
| valid | 559 | 0.681 (haz 0.740 / prod 0.622) | 0.358 (haz 0.507 / prod 0.210) | 0.91 |
| test | 990 | 0.653 (haz 0.721 / prod 0.586) | 0.358 (haz 0.493 / prod 0.223) | 0.92 |

Бейзлайны организаторов (test): TF-IDF+LR — 0.498 / 0.183, BERT-base —
0.667 / 0.165. То есть этот baseline уже сопоставим с BERT-бейзлайном в ST1 и
значительно выше в ST2; балансировка классов и title+text дают основной прирост.

## Грабли, заложенные в код

- **Солвер.** lbfgs/newton-cd для мультиклассовой классификации держат плотную
  матрицу весов `n_classes × n_features`; для `product` (1022 × 86k) это
  гигабайты и падение по памяти. Поэтому OVR + liblinear (разреженные веса).
  liblinear удалён в sklearn 1.12 — версия запинена в корневом `pyproject.toml`.
- **Closed-world потолок ST2.** ~8–9% строк eval имеют product-метку, отсутствующую
  в train (coverage 0.91–0.92 в таблице); такая модель их не предскажет в принципе.
  Для обхода нужен fallback по сходству с train-лейблами — см. [INSIGHTS.md](../../INSIGHTS.md).
- В `text` переводы строк и кавычки — грузить только pandas CSV-парсером.