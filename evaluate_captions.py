"""Сравнивает подписи модели и частую подпись из train по BLEU и ROUGE-L."""

from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from nltk.translate.bleu_score import corpus_bleu
import torch

from generate_caption import caption_from_features, load_decoder


FIELDS = ("method", "bleu_1", "bleu_4", "rouge_l_f1")


def most_frequent_caption(records):
    counts = Counter(tuple(tokens) for row in records for tokens in row["tokens"])
    return list(counts.most_common(1)[0][0])


def longest_common_subsequence(first, second):
    """Находит общую подпоследовательность слов с сохранением их порядка."""
    previous = [0] * (len(second) + 1)
    for word in first:
        current = [0]
        for index, other in enumerate(second, start=1):
            if word == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def rouge_l_f1(references, prediction):
    # Берём наилучшее совпадение среди эталонов одной фотографии.
    return max(
        2 * longest_common_subsequence(reference, prediction) / (len(reference) + len(prediction))
        for reference in references
    )


def summarize(method, references, predictions, rouge_scores):
    return {
        "method": method,
        "bleu_1": corpus_bleu(references, predictions, weights=(1.0,)),
        "bleu_4": corpus_bleu(references, predictions, weights=(0.25, 0.25, 0.25, 0.25)),
        "rouge_l_f1": mean(rouge_scores),
    }


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent
    prepared = root / "data" / "prepared"
    output = root / "results" / "evaluation"

    torch.set_num_threads(4)
    decoder, vocabulary, epoch = load_decoder(root / "models" / "caption_decoder.pt")
    train = json.loads((prepared / "train.json").read_text(encoding="utf-8"))
    validation = json.loads((prepared / "val.json").read_text(encoding="utf-8"))
    cache = torch.load(prepared / "val_features.pt", map_location="cpu", weights_only=True)
    positions = {name: index for index, name in enumerate(cache["names"])}
    if set(positions) != {row["image"] for row in validation}:
        raise ValueError("Имена в val.json и val_features.pt не совпадают.")

    baseline = most_frequent_caption(train)
    references = []
    predictions = []
    baseline_scores = []
    model_scores = []
    rows = []

    for index, record in enumerate(validation, start=1):
        name = record["image"]
        reference = record["tokens"]
        feature = cache["features"][positions[name]].unsqueeze(0)
        prediction = caption_from_features(decoder, feature, vocabulary)

        baseline_score = rouge_l_f1(reference, baseline)
        model_score = rouge_l_f1(reference, prediction)

        references.append(reference)
        predictions.append(prediction)
        baseline_scores.append(baseline_score)
        model_scores.append(model_score)
        rows.append({
            "image": name,
            "model_caption": " ".join(prediction),
            "baseline_caption": " ".join(baseline),
            "reference_captions": " | ".join(record["captions"]),
            "model_rouge_l_f1": model_score,
            "baseline_rouge_l_f1": baseline_score,
        })

        if index % 50 == 0:
            print(f"Проверено изображений: {index}/{len(validation)}", flush=True)

    summary = [
        summarize("frequent", references, [baseline] * len(validation), baseline_scores),
        summarize("resnet_lstm", references, predictions, model_scores),
    ]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "captions.csv", tuple(rows[0]), rows)
    write_csv(output / "summary.csv", FIELDS, summary)

    print(f"Изображений в val: {len(validation)}")
    print(f"Эпоха модели: {epoch}")
    print(f"Базовая подпись: {' '.join(baseline)}")
    for row in summary:
        print(
            f"{row['method']:<11} | BLEU-1: {row['bleu_1']:.4f} | "
            f"BLEU-4: {row['bleu_4']:.4f} | ROUGE-L: {row['rouge_l_f1']:.4f}"
        )
    print(f"Результаты: {output}")


if __name__ == "__main__":
    main()
