#!/usr/bin/env python3


import os
import sys
import csv
import glob
import time
import argparse
import logging
from pathlib import Path

from vishing_detector import VishingDetector
from vishing_logreg import (
    DEFAULT_MODEL_PATH,
    DEFAULT_TRAIN_DIR,
    LogisticRegressionVishingDetector,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def process_folder(
    input_dir: str,
    output_csv: str,
    model_path: str = None,
    threshold: float = None,
    verbose: bool = False,
    classifier: str = "logreg",
    train_dir: str = None,
    ml_model_path: str = None,
    retrain: bool = False,
):
    
    logger.info("Инициализация детектора (%s)...", classifier)
    if classifier == "baseline":
        detector_threshold = threshold if threshold is not None else 8.0
        detector = VishingDetector(vosk_model_path=model_path, threshold=detector_threshold)
    else:
        detector_threshold = threshold if threshold is not None else 0.5
        detector = LogisticRegressionVishingDetector(
            vosk_model_path=model_path,
            decision_threshold=detector_threshold,
            model_bundle_path=ml_model_path,
        )
        detector.ensure_model(
            model_path=ml_model_path,
            train_dir=train_dir,
            retrain=retrain,
        )
        if threshold is not None:
            detector.decision_threshold = threshold
            detector.threshold = threshold
        detector_threshold = detector.decision_threshold

    if detector.model is None:
        logger.warning(
            "⚠ Vosk модель не загружена! Для корректной работы необходима модель.\n"
            "  Скачайте модель: https://alphacephei.com/vosk/models\n"
            "  Рекомендуемая: vosk-model-ru-0.42 или vosk-model-small-ru-0.22\n"
            "  Запуск: python test_vishing.py --input_dir <dir> --model <model_path>"
        )

    
    wav_files = sorted(glob.glob(os.path.join(input_dir, "**", "*.wav"), recursive=True))
    if not wav_files:
        wav_files = sorted(glob.glob(os.path.join(input_dir, "*.wav")))

    if not wav_files:
        logger.error(f"Не найдено WAV файлов в {input_dir}")
        sys.exit(1)

    logger.info(f"Найдено {len(wav_files)} WAV файлов")

    
    results = []
    total_time = 0.0

    for i, wav_path in enumerate(wav_files, 1):
        filename = os.path.basename(wav_path)
        logger.info(f"[{i}/{len(wav_files)}] Обработка: {filename}")

        start_time = time.time()
        label, score, details = detector.predict(wav_path)
        elapsed = time.time() - start_time
        total_time += elapsed

        status = "МОШЕННИЧЕСТВО" if label == 0 else "НЕ мошенничество"
        score_label = "prob" if classifier == "logreg" else "score"
        logger.info(f"  → {status} ({score_label}={score:.2f}, time={elapsed:.1f}s)")

        if verbose and details.get("text_analysis", {}).get("matched_triggers"):
            triggers = details["text_analysis"]["matched_triggers"][:5]
            logger.info(f"    Триггеры: {triggers}")
        if verbose and details.get("transcript"):
            preview = details["transcript"][:100]
            logger.info(f"    Текст: {preview}...")
        if verbose and classifier == "logreg":
            logger.info(
                "    Fraud probability: %.3f (threshold=%.3f)",
                details.get("fraud_probability", score),
                details.get("decision_threshold", detector_threshold),
            )

        results.append((filename, label))

    
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Название файла", "label"])
        for filename, label in results:
            writer.writerow([filename, label])

    logger.info(f"\n{'='*50}")
    logger.info(f"Результаты сохранены в {output_csv}")
    logger.info(f"Обработано файлов: {len(results)}")
    logger.info(f"Мошеннических: {sum(1 for _, l in results if l == 0)}")
    logger.info(f"Не мошеннических: {sum(1 for _, l in results if l == 1)}")
    logger.info(f"Общее время: {total_time:.1f}s")
    logger.info(f"Среднее время на файл: {total_time / len(results):.1f}s")

    return results


def evaluate(results_csv: str, ground_truth_dir: str):
    
    gt = {}
    fraud_dir = os.path.join(ground_truth_dir, "Fraud")
    notfraud_dir = os.path.join(ground_truth_dir, "NotFraud")

    if os.path.isdir(fraud_dir):
        for f in glob.glob(os.path.join(fraud_dir, "*.wav")):
            gt[os.path.basename(f)] = 0
    if os.path.isdir(notfraud_dir):
        for f in glob.glob(os.path.join(notfraud_dir, "*.wav")):
            gt[os.path.basename(f)] = 1

    if not gt:
        logger.warning("Ground truth не найден")
        return

    
    predictions = {}
    with open(results_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        next(reader)  
        for row in reader:
            if len(row) >= 2:
                predictions[row[0]] = int(row[1])

    
    tp = fp = tn = fn = 0
    for filename, true_label in gt.items():
        pred_label = predictions.get(filename)
        if pred_label is None:
            continue
        if true_label == 0 and pred_label == 0:
            tp += 1  
        elif true_label == 1 and pred_label == 0:
            fp += 1  
        elif true_label == 1 and pred_label == 1:
            tn += 1  
        elif true_label == 0 and pred_label == 1:
            fn += 1  
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    logger.info(f"\n{'='*50}")
    logger.info("МЕТРИКИ КАЧЕСТВА")
    logger.info(f"{'='*50}")
    logger.info(f"  Accuracy:  {accuracy:.3f} ({tp+tn}/{total})")
    logger.info(f"  Precision: {precision:.3f}")
    logger.info(f"  Recall:    {recall:.3f}")
    logger.info(f"  F1-score:  {f1:.3f}")
    logger.info(f"  TP={tp}, FP={fp}, TN={tn}, FN={fn}")


def main():
    parser = argparse.ArgumentParser(
        description="Тест распознавания мошеннических разговоров"
    )
    parser.add_argument(
        "--input_dir", required=True,
        help="Папка с WAV файлами для анализа"
    )
    parser.add_argument(
        "--output", default="results.csv",
        help="Путь к выходному CSV файлу (по умолчанию: results.csv)"
    )
    parser.add_argument(
        "--model", default=None,
        help="Путь к модели Vosk (если не указан — попытка авто-загрузки)"
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help=(
            "Порог решения. Для baseline это raw score (по умолчанию: 8.0), "
            "для logreg — вероятность мошенничества (по умолчанию: auto)"
        )
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Подробный вывод (триггеры, фрагменты текста)"
    )
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Оценить качество (input_dir должен содержать Fraud/ и NotFraud/)"
    )
    parser.add_argument(
        "--classifier", choices=("logreg", "baseline"), default="logreg",
        help="Какой классификатор использовать (по умолчанию: logreg)"
    )
    parser.add_argument(
        "--train_dir",
        default=str(DEFAULT_TRAIN_DIR),
        help=(
            "Папка с обучающей выборкой Fraud/ и NotFraud/ для logreg "
            f"(по умолчанию: {DEFAULT_TRAIN_DIR})"
        )
    )
    parser.add_argument(
        "--ml_model",
        default=str(DEFAULT_MODEL_PATH),
        help=(
            "Путь к сохранённой logistic regression модели "
            f"(по умолчанию: {DEFAULT_MODEL_PATH})"
        )
    )
    parser.add_argument(
        "--retrain", action="store_true",
        help="Переобучить logistic regression модель даже если файл уже существует"
    )

    args = parser.parse_args()

    output_parent = Path(args.output).expanduser().resolve().parent
    output_parent.mkdir(parents=True, exist_ok=True)

    results = process_folder(
        input_dir=args.input_dir,
        output_csv=args.output,
        model_path=args.model,
        threshold=args.threshold,
        verbose=args.verbose,
        classifier=args.classifier,
        train_dir=args.train_dir,
        ml_model_path=args.ml_model,
        retrain=args.retrain,
    )

    if args.evaluate:
        evaluate(args.output, args.input_dir)


if __name__ == "__main__":
    main()
