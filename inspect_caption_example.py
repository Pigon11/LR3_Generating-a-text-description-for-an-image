import json
from pathlib import Path

from PIL import Image, ImageOps


def main():
    data_dir = Path(__file__).resolve().parent / "data"

    # Из JSON берём имя фотографии и список эталонных описаний.
    example = json.loads((data_dir / "example.json").read_text(encoding="utf-8"))
    image_path = data_dir / example["image"]

    # Учитываем ориентацию фотографии и приводим её к RGB.
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    print(f"Изображение: {image_path.name}")
    print(f"Размер: {image.width} × {image.height}")
    print(f"Эталонных описаний: {len(example['captions'])}")

    for number, caption in enumerate(example["captions"], start=1):
        print(f"{number}. {caption}")


if __name__ == "__main__":
    main()