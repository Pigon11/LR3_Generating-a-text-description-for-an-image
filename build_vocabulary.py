from collections import Counter
import json
from pathlib import Path


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = (PAD, BOS, EOS, UNK)
MIN_FREQUENCY = 2


def build_vocabulary(records):
    frequencies = Counter(
        token
        for record in records
        for caption in record["tokens"]
        for token in caption
    )

    # Частые слова идут первыми. При равной частоте сортируем по алфавиту.
    words = sorted(
        (token for token, count in frequencies.items() if count >= MIN_FREQUENCY),
        key=lambda token: (-frequencies[token], token),
    )

    vocabulary = {
        token: index for index, token in enumerate([*SPECIAL_TOKENS, *words])
    }
    return vocabulary, frequencies


def encode_caption(tokens, vocabulary):
    # Редкие и новые слова получают индекс <unk>.
    unknown_id = vocabulary[UNK]
    word_ids = [vocabulary.get(token, unknown_id) for token in tokens]
    return [vocabulary[BOS], *word_ids, vocabulary[EOS]]


def main():
    prepared_dir = Path(__file__).resolve().parent / "data" / "prepared"
    input_path = prepared_dir / "train.json"
    records = json.loads(input_path.read_text(encoding="utf-8"))

    vocabulary, frequencies = build_vocabulary(records)
    output_path = prepared_dir / "vocab.json"
    output_path.write_text(
        json.dumps(vocabulary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tokens = records[0]["tokens"][0]
    encoded = encode_caption(tokens, vocabulary)
    index_to_token = {index: token for token, index in vocabulary.items()}

    print(f"Уникальных токенов в train: {len(frequencies)}")
    print(f"Словарь со служебными токенами: {len(vocabulary)}")
    print(f"Служебные токены: {[(word, vocabulary[word]) for word in SPECIAL_TOKENS]}")
    print(f"Индексы первой подписи: {encoded}")
    print("Обратное преобразование:", " ".join(index_to_token[index] for index in encoded))
    print(f"Словарь сохранён: {output_path.name}")


if __name__ == "__main__":
    main()