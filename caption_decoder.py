import json
from pathlib import Path

import torch
from torch import nn

from build_vocabulary import PAD
from caption_dataset import make_caption_loader


class CaptionDecoder(nn.Module):
    def __init__(self, vocab_size, pad_id, embedding_size=128, hidden_size=256):
        super().__init__()

        # Каждому индексу слова соответствует вектор из 128 чисел.
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=pad_id)

        # Приводим 512 признаков снимка к вектору из 128 чисел.
        self.image_projection = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, embedding_size),
            nn.Tanh(),
        )

        # Вход LSTM — вектор слова плюс вектор снимка на каждом шаге.
        self.lstm = nn.LSTM(2 * embedding_size, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden_size, vocab_size))

    def forward(self, image_features, token_ids, state=None):
        words = self.embedding(token_ids)
        image = self.image_projection(image_features)

        # Один снимок сопровождает все слова его подписи.
        image_context = image.unsqueeze(1).expand(-1, token_ids.size(1), -1)
        lstm_input = torch.cat((words, image_context), dim=-1)

        outputs, state = self.lstm(lstm_input, state)
        return self.classifier(outputs), state


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    prepared_dir = Path(__file__).resolve().parent / "data" / "prepared"
    vocabulary = json.loads((prepared_dir / "vocab.json").read_text(encoding="utf-8"))

    pad_id = vocabulary[PAD]
    loader = make_caption_loader(prepared_dir, "train", vocabulary)
    features, inputs, targets = next(iter(loader))
    model = CaptionDecoder(len(vocabulary), pad_id).eval()

    with torch.inference_mode():
        logits, _ = model(features, inputs)

        # Каждая строка оценок соответствует одному целевому слову.
        criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
        loss = criterion(logits.reshape(-1, len(vocabulary)), targets.reshape(-1))

    print(f"Признаки изображений: {tuple(features.shape)}")
    print(f"Входные токены:       {tuple(inputs.shape)}")
    print(f"Оценки слов:          {tuple(logits.shape)}")
    print(f"Начальная ошибка:     {loss.item():.4f}")


if __name__ == "__main__":
    main()