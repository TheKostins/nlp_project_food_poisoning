# Полный test ST2 · ensemble_v2

До оценки выбран вариант [ensemble_v2](results/ensemble_v2/metrics.json) с ST2 0.551807 на 559 строках valid. Используем только train для обучения, поиска примеров и словаря. Правила отбора кандидатов и два голоса Swift по +2 оставляем как в [ensemble_v1](README.md#бустинг-и-ансамбль-со-swift). Из экспериментов с [калибровкой](LISTWISE.md) берём [decoder_v2](decoder_v2.json). Ранжировщик для обеих меток — HistGradientBoostingClassifier на 27 признаках и 30 кандидатах. BM25 используется для трёх примеров во втором запросе Swift. TextCNN и BGE в эту конфигурацию не входят.

Основной результат — строка ensemble на 997 строках в исходном порядке, включая пересечения с train. ST2 равен среднему macro-F1 точной опасности и macro-F1 продукта на строках с верной опасностью. Остальные строки в отчёте служат для диагностики этапов. Подбор параметров на test не проводится.

Команды из корня репозитория для нового прогона на локальном сервере. Первые три команды создают кеш и планы в пустых каталогах. Swift использует Swift-Qwen4-35B-A3B-oQ4e-mtp, температуру 0, reasoning low, контекст 65536, до 4096 токенов на ответ, до 12 записей на запрос и четыре параллельных запроса. Для каждого инцидента берём заголовок и первые 1400 символов нормализованного текста, 50 продуктов и 10 опасностей.

```bash
P=solutions/qwen_rerank
uv run python "$P/pipeline.py" prepare --split test --keep-overlap --cache test-full
uv run python "$P/pipeline.py" plan --cache test-full --run test_lex50
uv run python "$P/pipeline.py" plan --cache test-full --run test_lex50_bm25_3 --bm25-shots 3
RUN=test_lex50 bash "$P/swift_low.sh"
RUN=test_lex50_bm25_3 bash "$P/swift_low.sh"
OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 uv run python "$P/learned_rank.py" \
  --test-full --decoder "$P/decoder_v2.json" --swift-root "$P/artifacts/runs" \
  --out "$P/artifacts/runs/test_ensemble_v2"
```

Контрольные суммы SHA-256 исходных данных и заданий до инференса

| Файл | SHA-256 |
|---|---|
| incidents_train.csv | e1309f1d6d68b9047fa096de95403c6998df5af5c976b79d73b219cefddfb81a |
| incidents_test.csv | 3dd8102b0031cd272dbead22efc60a868c985cf32c3ea68379402de9d38c1e77 |
| test_lex50/jobs.jsonl | 231a3a5e58f1b0d31b1d21878b8365e96f0ab6e2510c9677fa6943a30cf80606 |
| test_lex50_bm25_3/jobs.jsonl | f960d417576c8af5ac6c27a227f57a502aed0ae908ffe95088e2173bcc105b91 |
