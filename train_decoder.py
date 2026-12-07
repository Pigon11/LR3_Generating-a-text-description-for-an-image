"""Обучает LSTM на сохранённых признаках изображений и эталонных подписях."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from build_vocabulary import PAD
from caption_dataset import make_caption_loader
from caption_decoder import CaptionDecoder


BATCH_SIZE = 32
LEARNING_RATE = 0.001
SEED = 42
HISTORY_FIELDS = ("epoch", "train_loss", "validation_loss", "seconds")


def run_epoch(model, loader, criterion, pad_id, optimizer=None):
    """Возвращает среднюю кросс-энтропию по действительным целевым токенам."""
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    token_total = 0

    with torch.set_grad_enabled(training):
        for features, inputs, targets in loader:
            if training:
                optimizer.zero_grad()

            logits, _ = model(features, inputs)
            loss_sum = criterion(logits.flatten(0, 1), targets.flatten())
            tokens = targets.ne(pad_id).sum().item()

            if training:
                (loss_sum / tokens).backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            loss_total += loss_sum.item()
            token_total += tokens

    return loss_total / token_total


def save_state(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8, help="Общее число эпох")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должно быть положительным числом.")

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    root = Path(__file__).resolve().parent
    prepared_dir = root / "data" / "prepared"
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    checkpoint_path = models_dir / "caption_checkpoint.pt"
    best_path = models_dir / "caption_decoder.pt"
    log_path = models_dir / "caption_training.csv"

    vocabulary = json.loads((prepared_dir / "vocab.json").read_text(encoding="utf-8"))
    pad_id = vocabulary[PAD]
    train_loader = make_caption_loader(prepared_dir, "train", vocabulary, BATCH_SIZE, SEED)
    val_loader = make_caption_loader(prepared_dir, "val", vocabulary, BATCH_SIZE, SEED)

    model = CaptionDecoder(len(vocabulary), pad_id)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []

    # Чекпоинт сохраняет модель, оптимизатор и состояние случайных генераторов.
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["vocabulary"] != vocabulary:
            raise SystemExit("Словарь не совпадает с чекпоинтом текущего обучения.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"])
        train_loader.generator.set_state(checkpoint["loader_rng"])
        history = checkpoint["history"]
        print(f"Загружен чекпоинт после эпохи {len(history)}.", flush=True)

    if len(history) >= args.epochs:
        print(f"Уже пройдено эпох: {len(history)}. Для продолжения увеличь --epochs.")
        return

    best_loss = min((row["validation_loss"] for row in history), default=float("inf"))

    for epoch in range(len(history) + 1, args.epochs + 1):
        start = perf_counter()
        train_loss = run_epoch(model, train_loader, criterion, pad_id, optimizer)
        validation_loss = run_epoch(model, val_loader, criterion, pad_id)

        seconds = round(perf_counter() - start, 1)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "seconds": seconds,
        })

        if validation_loss < best_loss:
            best_loss = validation_loss
            save_state(best_path, {
                "model": model.state_dict(),
                "vocabulary": vocabulary,
                "epoch": epoch,
                "validation_loss": validation_loss,
            })

        with log_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)

        save_state(checkpoint_path, {
            "model": model.state_dict(),
            "vocabulary": vocabulary,
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "loader_rng": train_loader.generator.get_state(),
            "history": history,
        })

        print(
            f"Эпоха {epoch}/{args.epochs} | train loss: {train_loss:.4f} | "
            f"val loss: {validation_loss:.4f} | {seconds:.1f} с",
            flush=True,
        )

    best = min(history, key=lambda row: row["validation_loss"])
    print(f"Лучшая эпоха: {best['epoch']} | val loss: {best['validation_loss']:.4f}")
    print(f"Лучшие веса: {best_path}")
    print(f"Журнал: {log_path}")


if __name__ == "__main__":
    main()
