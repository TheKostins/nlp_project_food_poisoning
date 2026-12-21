# ST2 на Windows

Команды выполняются в PowerShell из корня проекта. Обёртка `old\scripts\food.ps1` выводит фактический вызов Python. Все артефакты лежат в `runs\<Run>\<Split>`. Для нового набора признаков выберите новое имя `-Run`. Старые результаты Swift из `predictions` не перезаписываются.

## Окружения

CPU использует `.venv\Scripts\python.exe`. Зависимости для поиска и CatBoost установлены в этой среде. Для восстановления окружения с сохранением ML-группы используйте `uv sync --group retrieval --group ml`.

GPU использует существующий Windows Python 3.12 из `C:\courses\nlp\nlp_project\giga\.venv\Scripts\python.exe`. Путь можно заменить параметром `-GpuPython`. Нужны CUDA PyTorch, Unsloth, Transformers, PEFT, bitsandbytes, numpy, scikit-learn. Модели читаются из локальных Windows snapshots, скачивание выключено. Перед GPU-обучением остановите Basalt в его терминале, чтобы освободить видеопамять. Для CPU-этапа Basalt можно оставить.

## Быстрая проверка

```powershell
.\old\scripts\food.ps1 preview
.\old\scripts\food.ps1 rank
.\old\scripts\food.ps1 report
```

Если PowerShell блокирует ps1, эквивалентные команды для первых этапов:

```powershell
.\.venv\Scripts\python.exe -u old\scripts\food_rank.py --preview
.\.venv\Scripts\python.exe -u old\scripts\food_rank.py
.\.venv\Scripts\python.exe -u old\scripts\food_report.py
```

- preview строит индекс по всему train и меряет сырое ранжирование на valid, включая OOS. Результаты в `preview/metrics.json` и `preview/recall.json`. Сырые ранги получены объединением списков через RRF. Для hazard дополнительно учитывается ранг логистической регрессии.
- rank сначала делает тот же preview на valid. Затем пять GroupKFold по нормализованному тексту. Каждый тренировочный запрос получает кандидатов из других фолдов. На этих признаках учатся отдельные CatBoostRanker для hazard и product. Фолды с одинаковой конфигурацией кешируются в NPZ. Для изменения алгоритма используйте новый Run. Группы без правильной метки не обучают ранкер, но учитываются в recall и остаются в данных SFT.
- `oof.jsonl` содержит сырые списки OOF до CatBoost. Это предотвращает попадание предсказаний ранкера на собственных обучающих примерах в SFT. `jobs.jsonl` содержит кандидатов за пределами обучения после CatBoost. Между этими двумя списками возможен сдвиг распределения рангов.
- report читает CSV без инференса. `comparison.json` содержит метрики и частотные срезы, `compare.csv` содержит ответы по документам. Для valid добавлены оба варианта сокомандника. Его row_id — позиция в исходном CSV. Для наших предсказаний ключ — значение первой колонки.
- Сравниваем 559 valid без шести точных дублей train. ST2 равен среднему macro-F1 hazard и macro-F1 product на строках с верной опасностью. Это отдельный протокол ST2, здесь нет метрик категорий ST1.

## Giga-Embeddings

```powershell
.\old\scripts\food.ps1 cache
.\old\scripts\food.ps1 giga -Options @('--fold','eval')
```

cache считает замороженные векторы для заголовка и начала текста, а также названий из reference. Можно сразу вызывать giga, он создаёт кеш при отсутствии. Первый адаптер eval обучается на всём train для проверки на valid. Фиксированная матрица всех доступных названий продуктов служит набором целей. Giga учится приближать embedding документа к правильной строке матрицы, остальные классы входят в знаменатель softmax. Это обучение product. Для hazard остаются LR, поиск и CatBoost.

По умолчанию rank 16, максимум 32, 1 эпоха, smoothing 0.05, температура 0.04, длина 128 токенов, batch 8. Сохранение адаптера и оценок каждые 0.5 эпохи. В `runs\giga\valid\eval\epoch-0.5\metrics.json` смотрите recall, энтропию, разрыв top-1 и top-2, уверенность на правильных и ошибочных ответах. Это уверенность softmax по известным продуктам, она не калибрована. При нехватке памяти уменьшите batch. Если Unsloth на Windows несовместим с драйвером, можно задать `-GigaRun giga_peft -Options @('--backend','peft','--batch','4','--fold','eval')` и передавать это имя далее.

Пока GPU обучает адаптер, в другом терминале после готовности dense.npz можно обучить CPU-стекер с замороженными векторами:

```powershell
.\old\scripts\food.ps1 dense -Run hybrid
.\old\scripts\food.ps1 report -Run hybrid
```

Если хватает времени на полноценные OOF-признаки Giga LoRA:

```powershell
.\old\scripts\food.ps1 giga
.\old\scripts\food.ps1 tuned -Run tuned
.\old\scripts\food.ps1 report -Run tuned
```

giga без --fold обучает пять адаптеров на 4/5 и один на полном train. Завершённые фолды пропускаются. Для каждого используется последний запланированный чекпоинт. Для повторного обучения задайте новый GigaRun. Не подставляйте eval-адаптер в обучающие фолды.

### Несколько чекпоинтов Giga за одно обучение CatBoost

После завершения всех фолдов и eval можно взять сразу два сохранённых набора оценок.

```powershell
.\old\scripts\food.ps1 tuned -Run tuned_mix -Options @('--tuned-epoch','0.5','--tuned-epoch','1.0')
.\old\scripts\food.ps1 report -Run tuned_mix
```

Каждый чекпоинт даёт отдельные score, rank и gap. Также используется разность score позднего и раннего чекпоинтов. В RRF их общий вес равен одному каналу. Набор эпох одинаков для всех фолдов и eval.

Для нового двухэпохового обучения с прежним кешем используйте
` .\old\scripts\food.ps1 giga -GigaRun giga2 -Options @('--epochs','2','--cache-from','giga')`.
В следующих командах tuned укажите `-GigaRun giga2` и отдельный `-Run`.
После остановки повторите команду обучения с теми же параметрами. Новые запуски сохраняют state.pt после каждых 0.5 эпохи, включая веса адаптера, AdamW, состояния генераторов PyTorch и накопители эпохи. Старые адаптеры без state.pt пригодны для ранжирования. Прерванная половина эпохи с неполным состоянием сохраняется под отдельным именем и повторяется.

## Qwen3.5-9B QLoRA

Нужен готовый rank, dense или tuned. Для простого запуска с CPU-кандидатами используйте `-Run lex`. Не держите одновременно Basalt и Qwen в VRAM.

```powershell
.\old\scripts\food.ps1 sft -Run hybrid -Options @('--rank','16','--epochs','1','--accum','8')
.\old\scripts\food.ps1 report -Run hybrid
```

SFT использует 4-битную NF4-модель и LoRA на языковых слоях, loss только на токенах ответа. Порядок списков иногда перемешивается, часть примеров лишена правильного кандидата или всех подсказок. Каждые пол-эпохи сохраняется отдельный адаптер и на valid запускается генерация. Она может занять значительное время. Ни один чекпоинт автоматически не удаляется. Для повторного обучения передайте новый --tag. В логах token_confidence означает уверенность в токенах, включая синтаксис JSON. Для ошибок парсинга записывается retrieval_fallback и берётся top-1.

Независимое предложение Qwen с выбранным адаптером:

```powershell
.\old\scripts\food.ps1 qwen -Run hybrid -Options @('--independent','--adapter','runs\hybrid\valid\qwen\epoch-1.0','--tag','independent')
```

## Swift, предложения и ансамбль

Запустите Swift в Basalt на порту 8080 с alias swift. Если сервер уже загружен, повторный запуск не нужен.

```powershell
Set-Location C:\Basalt\basalt-v0.9.0-windows-x64
.\bin\basalt.exe serve .\models\Swift-Qwen4-35B-A3B-NVFP4.basalt --alias swift --host 127.0.0.1 --port 8080 --kv int8 --ple-io direct --max-context 24576 --max-running 16 --vram-reserve-mib 768
```

В другом терминале из корня проекта можно сразу проверить Swift после CPU rank. Для использования только preview добавьте --preview в Options.

```powershell
.\old\scripts\food.ps1 swift -Options @('--dry-run')
.\old\scripts\food.ps1 swift
.\old\scripts\food.ps1 report
```

Swift использует до 30 продуктов, 12 опасностей и 5 размеченных примеров. JSON ограничивает только форму, названия разрешены произвольные. По умолчанию effort low, лимит 512, до 20 запросов одновременно. Продолжение после остановки той же командой. Для нового промпта или конфигурации нужен новый --tag.

После короткого пути Giga и hybrid:

```powershell
.\old\scripts\food.ps1 swift -Run hybrid -Options @('--giga-scores','runs\giga\valid\eval\scores.npz','--tag','swift_giga')
```

После независимых предсказаний Qwen и Giga можно вместо этого сразу выполнить:

```powershell
.\old\scripts\food.ps1 swift -Run hybrid -Options @('--proposal','runs\hybrid\valid\independent','--giga-scores','runs\giga\valid\eval\scores.npz','--tag','guided')
.\old\scripts\food.ps1 vote -Run hybrid -Options @('--proposal','runs\hybrid\valid\guided','--proposal','runs\hybrid\valid\qwen\epoch-1.0\valid')
.\old\scripts\food.ps1 report -Run hybrid
```

vote не вызывает сервер. Каждая модель и CatBoost top-1 получают по голосу для каждого поля. При равенстве приоритет у первой модели. Не считайте такое голосование независимой оценкой, если одна модель уже видела ответы другой. В `responses.jsonl` сохраняются ответы и контекст, в `audit.json` — исправления, испорченные правильные ответы и выходы за пределы списка.

## Swift после tuned_mix

При работающем Basalt из корня проекта выполните

~~~powershell
.\old\scripts\food.ps1 swift -Run tuned_mix -Options @('--expanded','--effort','medium','--max-tokens','1024','--batch-size','24','--tag','swift_full')
~~~

Режим --expanded использует полный текст, все 50 продуктов и 15 опасностей из jobs.jsonl. Из кэша eval выбираются до 10 примеров по продуктам и до 5 по опасностям в порядке ранжирования меток. Повторяющиеся отрывки пропускаются. Для каждой метки доступен один опорный документ. В audit.json поле recovered показывает число исправлений среди случаев, где правильный ответ был ниже первого места в списке (recoverable). Поле spoiled показывает потери среди верных первых ответов. Поле oos_correct учитывает точные совпадения для меток вне обучающего словаря.

## Test с готовыми моделями tuned_mix

Остановите Basalt, чтобы освободить GPU. Из корня проекта выполните

~~~powershell
.\old\scripts\food.ps1 infer -Run tuned_mix
~~~

Команда работает только с test. Она читает векторы train и меток из runs/giga/valid/dense.npz, восстанавливает LoRA из eval/epoch-*/state.pt и загружает оба CatBoost из runs/tuned_mix/valid. Список эпох берётся из config.json ранкера. Фолды не пересчитываются. Вспомогательная логистическая регрессия hazard раньше не сохранялась, поэтому при первом запуске она обучается на train. Её оценки и векторы test сохраняются в runs/tuned_mix/test для повторного запуска. Валидационные документы не входят в индекс и словарь.

После завершения запустите Basalt и выполните

~~~powershell
.\old\scripts\food.ps1 swift -Split test -Run tuned_mix -Options @('--expanded','--effort','medium','--max-tokens','1024','--batch-size','24','--tag','swift_full')
.\old\scripts\food.ps1 report -Split test -Run tuned_mix
~~~

## Отдельный вариант с переобучением на train + valid

Используйте другое имя -Run для этого варианта, чтобы не смешивать результаты.

После фиксации конфигурации добавьте `-Split test` ко всем нужным этапам, замените valid на test в путях. Reference станет train + valid, оценка на всех 997 строках. Переобучите модели с тем же числом эпох. Для Qwen после SFT на test отдельная команда `qwen` с --adapter обязательна, по ходу обучения test не оценивается. Прежние анализы test уже видели его ошибки, поэтому это сравнение на известном бенчмарке.

