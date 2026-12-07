import json
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def build_encoder():
    weights = ResNet18_Weights.DEFAULT
    encoder = resnet18(weights=weights)

    # Убираем классификатор, чтобы получить вектор из 512 признаков.
    encoder.fc = nn.Identity()
    encoder.requires_grad_(False)
    return encoder.eval(), weights.transforms()


class CaptionImages(Dataset):
    def __init__(self, images_dir, records, transform):
        self.images_dir = images_dir
        self.names = [record["image"] for record in records]
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        image = read_rgb(self.images_dir / self.names[index])
        return self.transform(image)


@torch.inference_mode()
def extract_split(data_dir, split, encoder, transform):
    prepared_dir = data_dir / "prepared"
    records = json.loads((prepared_dir / f"{split}.json").read_text(encoding="utf-8"))
    dataset = CaptionImages(data_dir / "vizwiz" / split / "images", records, transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    batches = []

    for step, images in enumerate(loader, start=1):
        batches.append(encoder(images))
        if step % 25 == 0:
            processed = min(step * loader.batch_size, len(dataset))
            print(f"{split}: обработано {processed}/{len(dataset)}", flush=True)

    features = torch.cat(batches, dim=0)

    # Сохраняем имена в том же порядке, что и строки матрицы признаков.
    output_path = prepared_dir / f"{split}_features.pt"
    temporary_path = output_path.with_suffix(".tmp")
    torch.save({"names": dataset.names, "features": features}, temporary_path)
    temporary_path.replace(output_path)
    print(f"{split}: признаки {tuple(features.shape)} → {output_path.name}")


def main():
    torch.set_num_threads(4)
    data_dir = Path(__file__).resolve().parent / "data"
    encoder, transform = build_encoder()

    extract_split(data_dir, "train", encoder, transform)
    extract_split(data_dir, "val", encoder, transform)


if __name__ == "__main__":
    main()