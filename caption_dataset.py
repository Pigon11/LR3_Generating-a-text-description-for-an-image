from functools import partial
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from build_vocabulary import PAD, encode_caption


class CaptionDataset(Dataset):
    def __init__(self, prepared_dir, split, vocabulary):
        records = json.loads((prepared_dir / f"{split}.json").read_text(encoding="utf-8"))
        cache = torch.load(
            prepared_dir / f"{split}_features.pt", map_location="cpu", weights_only=True
        )
        self.features = cache["features"]

        # По имени файла находим строку с признаками нужного снимка.
        positions = {name: index for index, name in enumerate(cache["names"])}
        if set(positions) != {record["image"] for record in records}:
            raise ValueError(f"В разделе {split} имена изображений и признаков не совпадают.")

        self.samples = []
        for record in records:
            image_index = positions[record["image"]]
            for tokens in record["tokens"]:
                caption = torch.tensor(encode_caption(tokens, vocabulary), dtype=torch.long)
                self.samples.append((image_index, caption))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_index, caption = self.samples[index]
        return self.features[image_index], caption


def collate_captions(samples, pad_id):
    features, captions = zip(*samples)

    # Вход заканчивается последним словом, цель начинается с первого слова.
    decoder_inputs = [caption[:-1] for caption in captions]
    targets = [caption[1:] for caption in captions]

    return (
        torch.stack(features),
        pad_sequence(decoder_inputs, batch_first=True, padding_value=pad_id),
        pad_sequence(targets, batch_first=True, padding_value=pad_id),
    )


def make_caption_loader(prepared_dir, split, vocabulary, batch_size=32, seed=42):
    dataset = CaptionDataset(prepared_dir, split, vocabulary)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        collate_fn=partial(collate_captions, pad_id=vocabulary[PAD]),
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )


def main():
    prepared_dir = Path(__file__).resolve().parent / "data" / "prepared"
    vocabulary = json.loads((prepared_dir / "vocab.json").read_text(encoding="utf-8"))
    train_loader = make_caption_loader(prepared_dir, "train", vocabulary)
    val_loader = make_caption_loader(prepared_dir, "val", vocabulary)

    features, decoder_inputs, targets = next(iter(train_loader))
    print(f"Обучающих пар: {len(train_loader.dataset)}")
    print(f"Проверочных пар: {len(val_loader.dataset)}")
    print(f"Признаки:     {tuple(features.shape)}")
    print(f"Входы LSTM:   {tuple(decoder_inputs.shape)}")
    print(f"Цели LSTM:    {tuple(targets.shape)}")


if __name__ == "__main__":
    main()