# Vishing Detector

Репозиторий для распознавания мошеннических телефонных разговоров по `wav`-записям.

Проект содержит две модели:
- `baseline` — rule-based детектор на словаре триггеров и regex.
- `logreg` — основная модель: логистическая регрессия поверх ASR-текста, baseline-признаков и аудиостатистик.

Формат ответа соответствует заданию:

```text
Название файла;label
file1.wav;0
file2.wav;1
```

- `label = 0` — мошеннический разговор
- `label = 1` — не мошеннический разговор

## Результаты

Оценка проводилась на встроенных данных репозитория:
- обучение `logreg`: `vishing/samples` (`20 Fraud + 20 NotFraud`)
- тест: `vishing/test` (`30 Fraud + 30 NotFraud`)

| Модель | Train | Test | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | не требуется | 60 | 0.550 | 0.800 | 0.133 | 0.229 |
| `logreg` | 40 | 60 | 0.667 | 0.750 | 0.500 | 0.600 |

Дополнительно для `logreg`:
- лучшая `C` по 5-fold CV на `samples`: `2.0`
- выбранный probability threshold: `0.592`
- CV-качество на `samples`: `Accuracy 0.800`, `Precision 0.875`, `Recall 0.700`, `F1 0.778`

Вывод: логистическая регрессия заметно улучшает recall и итоговый F1 по сравнению с baseline. Именно поэтому `logreg` используется как модель по умолчанию.

## Архитектура

### 1. ASR

Для всех моделей используется офлайн-распознавание речи через [Vosk](https://alphacephei.com/vosk/).

- вход: `wav`, `16 kHz`, `mono`, `PCM16`
- транскрипт строится локально, без платных API
- если путь к модели не передан, код пытается автоматически скачать русскую модель Vosk

### 2. Baseline

Файл: `vishing_detector.py`

Baseline считает эвристический score по транскрипту:
- 7 категорий триггеров с весами
- 10 regex-паттернов типичных мошеннических конструкций
- бонусы за плотность триггеров и число затронутых категорий
- итоговое решение: `score >= threshold`

Этот режим сохранён как воспроизводимый baseline и доступен через `--classifier baseline`.

### 3. Основная модель `logreg`

Файл: `vishing_logreg.py`

`logreg` использует тот же ASR, но обучает бинарный классификатор на признаках двух типов:

- текстовые признаки:
  - `TF-IDF` по символьным `char_wb` n-граммам `(3, 5)` на ASR-транскрипте
- численные признаки:
  - baseline score
  - score по категориям
  - число найденных триггеров и regex
  - плотность триггеров
  - длина транскрипта
  - аудиостатистики `RMS`, `ZCR`, `MFCC0`, `voice_ratio`

Классификатор:
- `LogisticRegression`
- `class_weight="balanced"`
- подбор `C` по `5-fold CV`
- подбор decision threshold по CV-предсказаниям с оптимизацией `F1` для класса fraud

## Структура проекта

| Файл | Назначение |
|---|---|
| `vishing_detector.py` | baseline-детектор |
| `vishing_logreg.py` | обучение, сохранение, загрузка и инференс `logreg` |
| `test_vishing.py` | основной CLI-скрипт для прогона папки и оценки |
| `requirements.txt` | зависимости |
| `vishing/samples/` | обучающая выборка |
| `vishing/test/` | тестовая выборка |
| `artifacts/logreg_model.joblib` | сохранённая обученная модель `logreg` |
| `documentation.pdf` | пояснительная записка |
| `Задание_ML.pdf` | формулировка задания |

## Быстрый старт

### 1. Установка

```bash
git clone <repo_url>
cd vishing_solution

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Модель Vosk

Есть два варианта:

1. Ничего не делать: при первом запуске код попробует автоматически скачать маленькую русскую модель Vosk.
2. Скачать модель вручную и передать путь через `--model`.

Пример ручного варианта:

```bash
wget https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip
unzip vosk-model-small-ru-0.22.zip
```

Тогда запускать можно так:

```bash
python test_vishing.py --input_dir ./vishing/test --output results.csv --model ./vosk-model-small-ru-0.22
```

## Запуск

### Основной режим: `logreg`

Если файл модели `artifacts/logreg_model.joblib` отсутствует, скрипт автоматически обучит модель на `vishing/samples`, сохранит её и только потом начнёт предсказания.

Прогон произвольной папки с `wav`:

```bash
python test_vishing.py \
  --input_dir ./path_to_wav_folder \
  --output results.csv
```

Прогон вложенной структуры как в репозитории:

```bash
python test_vishing.py \
  --input_dir ./vishing/test \
  --output logreg_results.csv
```

Принудительное переобучение:

```bash
python test_vishing.py \
  --classifier logreg \
  --train_dir ./vishing/samples \
  --input_dir ./vishing/test \
  --output logreg_results.csv \
  --evaluate \
  --retrain
```

### Baseline

```bash
python test_vishing.py \
  --classifier baseline \
  --input_dir ./vishing/test \
  --output baseline_results.csv \
  --evaluate
```

### Подробный режим

```bash
python test_vishing.py \
  --input_dir ./vishing/test \
  --output logreg_results.csv \
  --evaluate \
  --verbose
```

## Полезные параметры CLI

| Аргумент | Значение |
|---|---|
| `--classifier` | `logreg` или `baseline` |
| `--input_dir` | папка с `wav` |
| `--output` | путь к итоговому `csv` |
| `--model` | путь к Vosk-модели |
| `--ml_model` | путь к сохранённой `logreg`-модели |
| `--train_dir` | обучающая выборка для `logreg` |
| `--retrain` | переобучить `logreg` заново |
| `--evaluate` | посчитать метрики, если в `input_dir` есть `Fraud/` и `NotFraud/` |
| `--verbose` | печатать транскрипт и сработавшие триггеры |
| `--threshold` | порог решения: raw score для `baseline`, fraud probability для `logreg` |

## Примеры сценариев

Оценка основной модели на встроенном тесте:

```bash
python test_vishing.py \
  --input_dir ./vishing/test \
  --output ./results/logreg_test.csv \
  --evaluate
```

Прогон папки с новыми записями без разметки:

```bash
python test_vishing.py \
  --input_dir ./new_calls \
  --output ./results/new_calls.csv
```

Использование baseline для сравнения:

```bash
python test_vishing.py \
  --classifier baseline \
  --input_dir ./new_calls \
  --output ./results/new_calls_baseline.csv
```

## Ограничения текущей версии

- Качество всё ещё ограничено качеством ASR на шумных телефонных записях.
- Обучающая выборка маленькая, поэтому `logreg` уже лучше baseline, но ещё не исчерпывает потенциал задачи.
- Для первого запуска `logreg` нужен либо интернет для автозагрузки модели Vosk, либо локально скачанная модель через `--model`.
