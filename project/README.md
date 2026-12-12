# Ранжирование документов VK MARCO

Участник на Kaggle — [ildarkh](https://www.kaggle.com/ildarkh). Для каждого запроса решение возвращает один `Score` на каждого кандидата из `objects.csv`. Чем больше скор, тем выше документ в выдаче. [Соревнование](https://www.kaggle.com/t/cc1cd78712d742e6873be32536efa54e)

## Подготовка

Из корня репозитория выполните команды ниже. Подойдут Python 3.11 и 3.12.

```bash
cd project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Скачайте архив на вкладке **Data** соревнования или командой ниже, если у вас настроен Kaggle CLI. Распакуйте архив в `project/data/`. [Данные соревнования](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data)

```bash
kaggle competitions download -c search-project-vk-ir-hse-fall-2026
```

Для любого режима нужны `objects.csv`, `vkmarco-doceval-queries.tsv` и `vkmarco-docs.tsv`. Для обучения CatBoost также нужны `vkmarco-doctrain-queries.tsv` и `vkmarco-doctrain-qrels.tsv` из того же архива.

Для запуска можно использовать компактный архив `vkmarco-solution-data.zip`. Он содержит те же запросы, разметку и кандидатов, а корпус ограничен 97 783 нужными документами. Передавайте скрипту папку с распакованными файлами.

## Запуск

### CatBoost с кросс-энкодером

Это выбранный вариант для сабмита и лучший CatBoost на сохранённой `validation` (**0,6829 nDCG@10**). Запустите команду из каталога `project/`.

```bash
python solution.py --model stack --device cuda --submission_file submission.csv data
```

Режим `stack` выбран по умолчанию. CatBoost использует 28 признаков, включая BM25F, TF-IDF, признаки текста и URL, скор USER-bge-m3 и сырой логит BGE Reranker v2 M3. Итоговый CSV содержит сырые скоры CatBoost в порядке строк `objects.csv`. [Сравнение вариантов](pipeline.ipynb)

### CatBoost без кросс-энкодера

Ключ `--no-cross-encoder` обучает отдельный CatBoost на 27 признаках. Остаются USER-bge-m3, BM25F и остальные текстовые признаки. BGE Reranker пропускается и при обучении, и при расчёте сабмита. В сохранённом прогоне этот вариант дал **0,6601 nDCG@10** на той же `validation`. [Сравнение вариантов](pipeline.ipynb)

```bash
python solution.py --model stack --no-cross-encoder --device cuda \
  --submission_file submission_no_cross.csv data
```

Для обоих вариантов `--include-rrf` отдельно добавляет гибрид BM25F и USER-bge-m3. Числа выше относятся к конфигурациям без этого признака.

| Модель | Лимит токенов | Символов основного текста | Пар или текстов в батче |
|---|---:|---:|---:|
| USER-bge-m3 | 1024 | 4000 | 16 |
| BGE Reranker v2 M3 | 1024 | 8000 | 32 |

На CUDA обе модели используют FP16. Кросс-энкодер оценивает каждую пару. В CSV его скоры по-прежнему называются `bge_2048`, хотя в новом прогоне лимит составляет 1024 токена.

### Google Colab

Выберите GPU в настройках среды выполнения. Загрузите обновлённый `solution.py` в `/content` и распакуйте туда же данные соревнования. Установите пакеты в ячейке, используя предустановленный CUDA PyTorch.

```python
%pip install sentence-transformers==5.7.0 transformers==5.24.1 catboost==1.2.10 pymorphy3==2.0.6 pymorphy3-dicts-ru==2.4.417150.4580142
```

```python
!python /content/solution.py --device cuda --submission_file /content/submission.csv /content
```

Для варианта без кросс-энкодера запустите отдельную команду.

```python
!python /content/solution.py --device cuda --no-cross-encoder --submission_file /content/submission_no_cross.csv /content
```

Если загрузили `rows.csv` в `/content`, добавьте `--train-bi-scores /content/rows.csv`. Скрипт возьмёт из файла готовые скоры USER-bge-m3 для размеченных пар. Скоры кросс-энкодера в этом файле отсутствуют.

Готовые логиты BGE можно передать через `--train-cross-scores` для всех размеченных пар выбранных сплитов и `--test-cross-scores` для пар из `objects.csv`. Оба файла должны содержать `QueryId,DocumentId,bge_2048`. Скрипт сопоставляет строки по идентификаторам запроса и документа. При нехватке видеопамяти уменьшите `--cross-batch-size` до 8 или `--bi-batch-size` до 8, сохранив длину входа.

### Kaggle Notebook

Включите GPU. Добавьте компактный ZIP как входные данные и разместите `solution.py` в `/kaggle/working`. Следующая ячейка найдёт ZIP в `/kaggle/input` и распакует его.

```python
from pathlib import Path

archive = next(Path("/kaggle/input").rglob("vkmarco-solution-data.zip"))
!unzip -qn "{archive}" -d /kaggle/working/solution-data
```

С кросс-энкодером.

```python
!python /kaggle/working/solution.py --device cuda --submission_file /kaggle/working/submission.csv /kaggle/working/solution-data
```

Выполнение этой команды с кросс-энкодером заняло **2 ч 46 мин 52 с** в среде **Kaggle GPU T4 ×2**.

Без кросс-энкодера.

```python
!python /kaggle/working/solution.py --device cuda --no-cross-encoder --submission_file /kaggle/working/submission_no_cross.csv /kaggle/working/solution-data
```

Если данные уже распакованы, передайте последним аргументом папку, в которой находится `objects.csv`.

### Предыдущие варианты

Каскад E5 Small и BGE из [notebook.ipynb](notebook.ipynb) доступен через `--model cascade`. E5 ранжирует всех кандидатов с лимитом 256 токенов, BGE переоценивает топ-15 с лимитом 1024. Переоценённые кандидаты получают `Score = 1 / (60 + ранг BGE)`, остальные получают ранг E5 со знаком минус.

```bash
python solution.py --model cascade --submission_file submission_best_cascade.csv data
```

Для предыдущего сабмита с DiTy используйте `--model cross-encoder`. DiTy оценивает все пары с лимитом 256 токенов и записывает в CSV целочисленные ранги. [Сохранённый сабмит DiTy](submission_cross_encoder.csv) · [Ноутбук DiTy](crossencoder_only.ipynb)

Все режимы записывают CSV со столбцами `ObjectId,Score` и одной строкой на исходный объект. `--device auto` выбирает доступный ускоритель или CPU. Устройство также можно указать явно через `--device cpu`, `--device mps` или `--device cuda`. При нехватке памяти можно уменьшить `--cross-batch-size`, например до 1.

## Веса

Веса скачиваются автоматически с Hugging Face при первом запуске. В скрипте закреплены ревизии чекпоинтов. Для запуска с уже заполненным локальным кэшем можно передать `--local-files-only`. В режиме `stack` скрипт обучает CatBoost на 600 запросах из разметки соревнования и выбирает число итераций на 200 отдельных запросах.

| Режим или роль | Чекпоинт |
|---|---|
| Кросс-энкодер режима `cross-encoder` | [DiTy/cross-encoder-russian-msmarco](https://huggingface.co/DiTy/cross-encoder-russian-msmarco) |
| Биэнкодер прежнего каскада | [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) |
| Биэнкодер CatBoost | [deepvk/USER-bge-m3](https://huggingface.co/deepvk/USER-bge-m3) |
| Кросс-энкодер каскада и стека | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) |

## Время и память

- Корпус занимает около **16,8 ГБ**. Для архива, распакованных данных, окружения и весов стоит оставить **30–40 ГБ на диске**.
- **CatBoost по умолчанию.** Без готовых скоров BGE обрабатывает 34 715 размеченных и 63 546 тестовых пар с лимитом 1024 токена. Отдельно считаются скоры USER-bge-m3. Ориентир по памяти — **16 ГБ ОЗУ** и **16 ГБ видеопамяти**. Пиковая память не измерялась. [Замер полного прогона](#kaggle-notebook) · [Настройки стека](pipeline.ipynb)
- **Каскад E5 + BGE.** В сохранённом прогоне на Colab T4 обработка 63 342 документов моделью E5 заняла **9 мин 10 с**, а BGE обработал топ-15 за **23 мин 17 с**. Чтение корпуса и загрузка весов идут отдельно. Для нового прогона ориентир — **16 ГБ ОЗУ** и CUDA GPU с **16 ГБ видеопамяти**. Пиковая память не измерялась. CPU поддерживается, полный расчёт будет дольше. [Логи прогона каскада](notebook.ipynb)
- **DiTy.** Сохранённый прогон на 63 546 парах занял **26 мин 46 с** на этапе инференса. Загрузка данных и весов идут отдельно. Подходит CPU, но расчёт может занять дольше. **8–16 ГБ ОЗУ** — ориентир, пиковая память не измерялась. [Лог прогона](crossencoder_only.ipynb)

## Ноутбуки

- [notebook.ipynb](notebook.ipynb) сравнивает BM25, биэнкодеры, RRF, кросс-энкодеры, CatBoost и LoRA. Лучший вариант в сохранённом локальном прогоне — E5 Small и BGE с реранжированием топ-15, **0,7696 nDCG@10** с линейными весами релевантности.
- [pipeline.ipynb](pipeline.ipynb) — эксперимент со стеком. Показывает признаки, включая TF‑IDF, IDF-покрытие и совпадения в URL, и сравнивает CatBoost со скором BGE и без него. Для обучения, ранней остановки и итоговой локальной оценки отведено **600, 200 и 300 запросов** соответственно. В этом ноутбуке nDCG@10 использует веса `2**rel - 1`, как в формуле соревнования.
