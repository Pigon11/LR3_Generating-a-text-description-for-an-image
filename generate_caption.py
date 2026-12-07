"""Генерирует английскую подпись для одного изображения PNG, BMP или JPG."""

import argparse
from pathlib import Path

import torch

from build_vocabulary import BOS, EOS, PAD, UNK
from caption_decoder import CaptionDecoder
from extract_features import build_encoder, read_rgb


ROOT = Path(__file__).resolve().parent
SUPPORTED_IMAGES = {".png", ".bmp", ".jpg", ".jpeg"}
DEFAULT_MAX_WORDS = 30


def load_decoder(weights_path):
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    vocabulary = checkpoint["vocabulary"]
    decoder = CaptionDecoder(len(vocabulary), vocabulary[PAD])
    decoder.load_state_dict(checkpoint["model"])
    return decoder.eval(), vocabulary, checkpoint["epoch"]


@torch.inference_mode()
def caption_from_features(decoder, features, vocabulary, max_words=DEFAULT_MAX_WORDS):
    """Строит подпись по одному вектору признаков, по одному слову за шаг."""
    index_to_word = {index: word for word, index in vocabulary.items()}
    end_id = vocabulary[EOS]
    forbidden = [vocabulary[token] for token in (PAD, BOS, UNK)]

    current = torch.tensor([[vocabulary[BOS]]], device=features.device)
    state = None
    generated_ids = []

    for position in range(max_words):
        logits, state = decoder(features, current, state)
        scores = logits[0, -1].clone()
        scores[forbidden] = -torch.inf

        # Сначала генерируем хотя бы одно слово.
        if position == 0:
            scores[end_id] = -torch.inf

        # Блокируем слово, если оно повторит уже встречавшийся фрагмент из трёх слов.
        previous_two = generated_ids[-2:]
        repeated = [
            generated_ids[index + 2]
            for index in range(len(generated_ids) - 2)
            if generated_ids[index:index + 2] == previous_two
        ]
        if repeated:
            scores[repeated] = -torch.inf

        token_id = scores.argmax().item()
        if token_id == end_id:
            break

        generated_ids.append(token_id)
        current = torch.tensor([[token_id]], device=features.device)

    return [index_to_word[index] for index in generated_ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path, default=ROOT / "data" / "VizWiz_val_00000002.jpg",
        help="Изображение, для которого нужна подпись",
    )
    parser.add_argument(
        "output", nargs="?", type=Path, default=ROOT / "results" / "generated_caption.txt",
        help="Куда записать подпись",
    )
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "models" / "caption_decoder.pt",
        help="Сохранённые веса декодера",
    )
    parser.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    args = parser.parse_args()

    if args.input.suffix.lower() not in SUPPORTED_IMAGES:
        parser.error("Входное изображение должно быть в формате PNG, BMP или JPG.")
    if not args.input.is_file():
        parser.error(f"Изображение не найдено: {args.input}")
    if not args.weights.is_file():
        parser.error(f"Веса декодера не найдены: {args.weights}")
    if args.output.suffix.lower() != ".txt":
        parser.error("Укажи выходной файл с расширением .txt.")
    if args.max_words < 1:
        parser.error("--max-words должно быть положительным числом.")

    try:
        image = read_rgb(args.input)
    except OSError as error:
        parser.error(f"Не удалось открыть изображение: {error}")

    torch.set_num_threads(4)
    encoder, transform = build_encoder()
    decoder, vocabulary, epoch = load_decoder(args.weights)

    with torch.inference_mode():
        features = encoder(transform(image).unsqueeze(0))
        words = caption_from_features(decoder, features, vocabulary, args.max_words)

    caption = " ".join(words)
    caption = caption[0].upper() + caption[1:] + "."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(caption + "\n", encoding="utf-8")

    print(f"Изображение: {args.input.name}")
    print(f"Эпоха модели: {epoch}")
    print(f"Описание: {caption}")
    print(f"Подпись сохранена: {args.output}")


if __name__ == "__main__":
    main()
