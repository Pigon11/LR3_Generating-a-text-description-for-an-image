import json
from pathlib import Path
import re


TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def tokenize(caption):
    # Приводим буквы к нижнему регистру и сохраняем апостроф внутри слова.
    normalized = caption.lower().replace("’", "'")
    return TOKEN_PATTERN.findall(normalized)


def prepare_split(data_dir, output_dir, split):
    split_dir = data_dir / "vizwiz" / split
    manifest_path = split_dir / "captions.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Файл не найден: {manifest_path}. Распакуй архив в корень проекта.")

    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    prepared = []

    for row in source:
        image_path = split_dir / "images" / row["image"]
        if not image_path.is_file():
            raise SystemExit(f"Изображение не найдено: {image_path}")

        tokens = [tokenize(caption) for caption in row["captions"]]
        if not tokens or not all(tokens):
            raise ValueError(f"В описаниях файла {row['image']} найдена пустая подпись.")

        # Сохраняем исходные подписи для оценки и токены для обучения.
        prepared.append(
            {"image": row["image"], "captions": row["captions"], "tokens": tokens}
        )

    output_path = output_dir / f"{split}.json"
    output_path.write_text(
        json.dumps(prepared, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    caption_count = sum(len(row["captions"]) for row in prepared)
    print(f"{split}: изображений {len(prepared)}, подписей {caption_count}")
    return prepared


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    output_dir = data_dir / "prepared"
    output_dir.mkdir(parents=True, exist_ok=True)

    train = prepare_split(data_dir, output_dir, "train")
    prepare_split(data_dir, output_dir, "val")

    print(f"Исходная подпись: {train[0]['captions'][0]}")
    print(f"Токены: {train[0]['tokens'][0]}")


if __name__ == "__main__":
    main()