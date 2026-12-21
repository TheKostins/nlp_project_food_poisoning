# Food hazard detection — определение опасностей в отзывах о пищевой продукции

Текущий фокус проекта — [классификация категорий ST1](scripts/ST1.md). Предыдущий пайплайн и [инструкция по его запуску](old/scripts/FOOD_RUNS.md) находятся в `old/scripts/`.

Курсовой проект по классификации текста пищевых инцидентов. Репозиторий содержит
датасет **SemEval-2025 Task 9: The Food Hazard Detection Challenge** — короткие
заголовки отзывов (recall — уведомления об отзыве пищевой продукции из продажи)
с сайтов официальных агентств пищевой безопасности (FDA, FSIS, порталы ЕС и др.).
Разметка ручная: каждый текст разметили два эксперта по пищевой
безопасности (food science / food technology, Agroknow).

- Сайт задачи: https://food-hazard-detection-semeval-2025.github.io
- Статья: Randl, Pavlopoulos, Henriksson, Lindgren, Bakagianni (SemEval-2025),
  [ACL Anthology](https://aclanthology.org/2025.semeval-1.325/) | [arXiv:2503.19800](https://arxiv.org/abs/2503.19800)
- Лицензия датасета: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  Zenodo DOI [10.5281/zenodo.10820657](https://zenodo.org/doi/10.5281/zenodo.10820657)
- Что делали другие команды с этим датасетом: см. [INSIGHTS.md](INSIGHTS.md)

## Локальное окружение

Из корня проекта выполните `uv sync` для лексического поиска и оценки
или `uv sync --group ml` для окружения с PyTorch, Transformers, Datasets и Accelerate.
При повторном `uv sync` указывайте ту же группу, чтобы сохранить ML-пакеты.
Команда `uv run --group ml python ...` также подключает их для запуска.

Общие требования хранятся в `pyproject.toml`. У каждого разработчика свои
`uv.lock`, `uv.toml`, `.python-version` и `pyrightconfig.json`. Для воспроизведения
эксперимента сохраняйте копию локального `uv.lock` вместе с результатами.

## Датасет

| Файл | Строк | Размер | Разметка |
|---|---|---|---|
| `incidents_train.csv` | 5 082 | 12.9 MB | полная |
| `incidents_valid.csv` | 565 | 1.4 MB | полная |
| `incidents_test.csv` | 997 | 2.5 MB | полная |

Всего 6 644 строки, английский язык, 1994–2022 гг., 9 стран-отчитчиков
(`us`, `au`, `ca`, `uk`, `ie`, `hk`, `na`, `sg`, `scot`). Файлы скачаны без изменений
из [репозитория организаторов](https://github.com/food-hazard-detection-semeval-2025/food-hazard-detection-semeval-2025.github.io/tree/main/data).

Длина полей:

- `title` (заголовок отзыва) — основной вход: от 5 до 277 символов, в среднем 88;
- `text` (полный текст отзыва) — необязательный вход: от 56 до 48 318 символов,
  в среднем ~2 329 (данные по всем сплитам, по обзорной статье).

## Задача: два этапа

На вход подаётся заголовок отзыва (`title`) или полный текст (`text`). Модель должна
предсказать четыре метки. Задача разделена на два этапа разной гранулярности,
и именно их взаимодействие задаёт метрику (см. ниже).

### Этап 1 (ST1) — грубая классификация: категории

Предсказываются две категорийные метки:

- **`hazard-category`** — тип опасности, 10 классов;
- **`product-category`** — группа продукции, 22 класса.

Категории построены организаторами на основе онтологий: у каждого точного значения
`hazard`/`product` есть своя категория. Распределение сильно несбалансированное.

**10 категорий опасностей** (число примеров в train; примеры значений `hazard`
внутри категории — тоже из train):

| hazard-category | Train | Примеры значений `hazard` |
|---|---|---|
| `allergens` | 1 854 | `milk and products thereof`, `peanuts and products thereof`, `soybeans and products thereof` |
| `biological` | 1 741 | `listeria monocytogenes`, `salmonella`, `escherichia coli` |
| `foreign bodies` | 561 | `plastic fragment`, `metal fragment`, `glass fragment`, `stones` |
| `fraud` | 371 | `incorrect labeling`, `mislabelled`, `unauthorised placing on the market` |
| `chemical` | 287 | `Aflatoxin`, `antibiotics, vet drugs`, `sulfamethazine unauthorised` |
| `other hazard` | 134 | `processing`, `specified risk material (srm)` |
| `packaging defect` | 54 | `damaged packaging`, `bulging packaging`, `improper packaging` |
| `organoleptic aspects` | 53 | `spoilage`, `abnormal smell`, `taste disturbance` |
| `food additives and flavourings` | 24 | `e 425 - konjac unauthorised` |
| `migration` | 3 | (в train единственное значение — `other`) |

**22 категории продукции** (число примеров в train; примеры значений `product` — из train):

| product-category | Train | Примеры значений `product` |
|---|---|---|
| `meat, egg and dairy products` | 1 434 | `sausage`, `ham slices`, `smoked sausage` |
| `cereals and bakery products` | 671 | `cakes`, `biscuits`, `cookies` |
| `fruits and vegetables` | 535 | `olives`, `chillies`, `sesame paste` |
| `prepared dishes and snacks` | 469 | `hot dogs`, `cooked chicken`, `pastry` |
| `seafood` | 268 | `sardines`, `prawns`, `anchovy paste` |
| `soups, broths, sauces and condiments` | 264 | `soy sauce`, `pasta sauce`, `tomato sauce` |
| `nuts, nut products and seeds` | 262 | `peanuts`, `pistachio nuts`, `tahini` |
| `ices and desserts` | 222 | `ice cream`, `pudding`, `chocolate mousse` |
| `cocoa and cocoa preparations, coffee and tea` | 210 | `chocolates`, `tea`, `chocolate and hazelnut spread` |
| `confectionery` | 170 | `candies`, `jam`, `milk chocolate covered raisins` |
| `non-alcoholic beverages` | 134 | `juices`, `orange juice`, `water for human consumption` |
| `dietetic foods, food supplements, fortified foods` | 131 | `baby food`, `protein powder`, `dietary supplement` |
| `herbs and spices` | 125 | `sesame seeds`, `spice mix`, `crushed red pepper` |
| `alcoholic beverages` | 59 | `rum`, `whisky`, `spirits` |
| `other food product / mixed` | 55 | `tofu`, `nacho chips`, `Veggie Burger` |
| `pet feed` | 20 | `pet feed` |
| `fats and oils` | 19 | `olive oil`, `palm oil`, `margarine` |
| `food additives and flavourings` | 8 | `flavours`, `colours`, `emulsifiers, stabilizers, thickeners and gelling agents` |
| `honey and royal jelly` | 8 | `honey`, `honeycomb`, `natural honey` |
| `food contact materials` | 7 | `plastics`, `varnishes and coatings` |
| `feed materials` | 6 | `herbal premix`, `feed materials` |
| `sugars and syrups` | 5 | `syrup`, `sugar`, `coconut sugar` |

### Этап 2 (ST2) — точечная классификация: «векторы»

Предсказываются точные (fine-grained) метки:

- **`hazard`** — конкретная опасность: 128 значений в train (например,
  `salmonella`, `listeria monocytogenes`, `plastic fragment`);
- **`product`** — конкретный продукт: 1022 значения в train (например, `chicken`,
  `ice cream`, `oysters`); объединение по всем трём файлам — 1142 значения.

Смысл ST2 — слой объяснимости (explainability): организаторы хотят, чтобы точные
метки `hazard`/`product` объясняли, почему модель отнесла отзыв к данной категории ST1.
Это отдельный под-таск, и он заметно тяжелее ST1: из-за длинного «хвоста» классов
качество на ST2 у лучших команд почти в 1.5 раза ниже, чем на ST1.

Важная деталь: в test встречаются 82 значения `product`, которых нет в train
(затрагивают 84 строки ≈ 8.4% теста), в valid — 46 значений / 49 строк. Значит,
для ST2 «закрытый мир» не работает: нужен механизм обработки незнакомых значений
(например, сопоставление по строковому/семантическому сходству или откат на категорию).

### Как оцениваются этапы

ST1 и ST2 оцениваются отдельно. В ST1 для оценки категории продукта нужно угадать
категорию опасности. В ST2 для оценки точного продукта нужно угадать точную
опасность. Предсказания ST1 в расчёт ST2 не входят.

## Метрика

Итоговый балл — среднее двух macro-F1:

```
score = ( macro-F1(hazard-лейблы) + macro-F1(product-лейблы | hazard угадан верно) ) / 2
```

Функция скоринга с сайта задачи:

```python
from sklearn.metrics import f1_score

def compute_score(hazards_true, products_true, hazards_pred, products_pred):
  # f1 для hazards:
  f1_hazards = f1_score(
    hazards_true,
    hazards_pred,
    average='macro'
  )

  # f1 для products:
  f1_products = f1_score(
    products_true[hazards_pred == hazards_true],
    products_pred[hazards_pred == hazards_true],
    average='macro'
  )

  return (f1_hazards + f1_products) / 2.
```

Ключевые свойства:

- **macro-F1** — недвзвешенное среднее F1 по всем классам, поэтому редкие классы
  весят столько же, сколько частые (отсюда важность борьбы с дисбалансом);
- **product-F1 считается только по строкам, где `hazards_pred == hazards_true`** —
  то есть если модель ошиблась в hazard, её product-предсказание для этой строки
  в метрику не попадёт вовсе;
- интуитивная интерпретация: всё угадано ⇒ **1.0**; hazard угадан верно, но все
  продукты неверны ⇒ **0.5**; hazard угадан неверно ⇒ **0.0** независимо от того,
  насколько угаданы продукты;
- в ST1 «hazard-лейблами» являются `hazard-category`, в ST2 — точный `hazard`.

Ориентиры качества (по обзорной статье): бейзлайны организаторов TF-IDF +
логистическая регрессия — 0.498 / 0.183 (ST1 / ST2), fine-tuned BERT-base —
0.667 / 0.165; лучшие системы челленджа — 0.8223 (ST1, команда Anastasia) и
0.5473 (ST2, команда SRCB). Подробный разбор подходов — в [INSIGHTS.md](INSIGHTS.md).

## Результаты проекта

На **559 строках valid** ансамбль `ensemble_v2` получил **ST2 0.5518**. Ансамбль объединяет
два прогона Swift-Qwen4 и градиентный бустинг, затем выбирает метки с учётом
ожидаемого macro-F1 на всей выборке. Из valid исключены шесть совпадений
с train по паре (`title`, `text`).

| Метод | ST1 | Macro-F1 опасности ST2 | Условный macro-F1 продукта ST2 | ST2 |
|---|---:|---:|---:|---:|
| [TF-IDF + LR](baselines/tf-idf/README.md) | 0.681 | 0.507 | 0.210 | 0.358 |
| Первый кандидат по каждой метке | 0.708 | 0.507 | 0.289 | 0.398 |
| [Swift-Qwen4, выбор обеих меток](solutions/qwen_rerank/README.md) | 0.795 | 0.611 | 0.343 | 0.477 |
| Swift-Qwen4 с тремя примерами по BM25 | 0.783 | 0.599 | 0.367 | 0.483 |
| Бустинг и голоса двух прогонов Swift | 0.802 | 0.657 | 0.386 | 0.522 |
| [Ансамбль с совместным выбором меток](solutions/qwen_rerank/README.md#бустинг-и-ансамбль-со-swift) | 0.804 | 0.685 | 0.400 | 0.542 |
| [Ансамбль v2](solutions/qwen_rerank/TEST.md) | 0.812 | 0.700 | 0.404 | **0.552** |

Для TF-IDF + LR категории предсказывались напрямую. Для остальных методов
[ST1 на valid](solutions/qwen_rerank/results/st1_valid.csv) рассчитан по точным
меткам ST2 и самой частой категории каждой метки в train.

Параметры ансамбля подобраны на ST2 valid и зафиксированы до оценки на test.
На [полном test из 997 строк](solutions/qwen_rerank/results/st1_test.csv)
`ensemble_v2` получил **ST1 0.7822** и **ST2 0.4997**. В оценку вошли все семь
совпадений с train.

## Примеры заданий

### Из статьи (Table 1, Randl et al., 2025)

```text
Заголовок: "Randsland brand Super Salad Kit recalled due to Listeria monocytogenes"
  ST1:  hazard-category = biological,      product-category = fruits and vegetables
  ST2:  hazard = listeria monocytogenes,   product = salads
```

```text
Заголовок: "Create Common Good Recalls Jambalaya Products Due To Misbranding
            and Undeclared Allergens"
  ST1:  hazard-category = allergens,       product-category = meat, egg and dairy products
  ST2:  hazard = milk and products thereof, product = meat preparations
```

```text
Заголовок: "Nestlé Prepared Foods Recalls Lean Cuisine Baked Chicken Meal Products
            Due to Possible Foreign Matter Contamination"
  ST1:  hazard-category = foreign bodies,  product-category = prepared dishes and snacks
  ST2:  hazard = plastic fragment,         product = cooked chicken
```

Обратите внимание: в этих примерах ответа может дословно не быть в заголовке —
«Foreign Matter Contamination» нужно рассудить как `plastic fragment` /
`foreign bodies`, а «Undeclared Allergens» — как конкретный аллерген
`milk and products thereof`. Это не keyword-задача.

### Простые примеры из датасета (`incidents_train.csv`)

В train 756 строк, где точный `hazard` дословно содержится в заголовке — вот
самые наглядные из них:

```text
Заголовок: "Oysters recalled due to Salmonella"
  ST1:  hazard-category = biological,  product-category = seafood
  ST2:  hazard = salmonella,           product = oysters
```

```text
Заголовок: "Almond in coffee beans by Lorge  from Ireland"
  ST1:  hazard-category = allergens,   product-category = cocoa and cocoa preparations, coffee and tea
  ST2:  hazard = almond,               product = coffee beans
```

```text
Заголовок: "Bertolli brand olive oil recalled due to spoilage"
  ST1:  hazard-category = organoleptic aspects,  product-category = fats and oils
  ST2:  hazard = spoilage,                       product = olive oil
```

```text
Заголовок: "Great Value Popping Corn recalled due to presence of insects"
  ST1:  hazard-category = foreign bodies,        product-category = cereals and bakery products
  ST2:  hazard = insects,                        product = corn
```

```text
Заголовок: "Patulin in apple juice by Castlewood Farm from Ireland"
  ST1:  hazard-category = chemical,              product-category = non-alcoholic beverages
  ST2:  hazard = patulin,                        product = apple juice
```

В этих примерах опасность и продукт легко извлекаются из заголовка. Большинство
реальных строк сложнее: формулировки агентств различаются, часть информации есть
только в полном тексте, а хвостовые классы (`migration`, `food additives and
flavourings`) встречаются в данных единицами раз.

## Schema

Все три CSV имеют одинаковые колонки:

| Колонка | Тип | Описание |
|---|---|---|
| *(без имени)* | int | индекс строки; удалять при загрузке (`pandas: index_col=0`) |
| `year`, `month`, `day` | int | дата отзыва |
| `country` | str | код страны-отчитчика (`us`, `ca`, …) |
| `title` | str | заголовок отзыва (основной вход) |
| `text` | str | полный текст отзыва (дополнительный вход; можно использовать вместо `title` или вместе с ним) |
| `hazard-category` | str | метка ST1, 10 классов |
| `product-category` | str | метка ST1, 22 класса |
| `hazard` | str | метка ST2, 128 значений в train |
| `product` | str | метка ST2, 1022 значения в train |

Замечания:

- Классы сильно несбалансированы: в train доминируют `allergens` (1 854) и
  `biological` (1 741); именно длинный хвост значений hazard/product делает ST2 сложным.
- Для экспериментов выше словарь строится только по train (128 опасностей и
  1022 продукта). Использование разметки valid или test для расширения словаря
  привело бы к утечке.
- В `text` есть переносы строк и кавычки — парсите настоящим CSV-парсером,
  а не `split(',')`.
- В данных есть дубликаты (подтверждено и в статье организаторов): 6 строк
  пересекаются train∩valid и 7 — train∩test. Удалите их при загрузке, иначе
  будет утечка данных.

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
