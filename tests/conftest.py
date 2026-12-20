from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class FakeTokenizer:
    """Whitespace-separated word-level tokenizer (for offline tests).

    " ?" becomes the single token "?" and acts as the placeholder.
    """

    chat_template = None

    def __init__(self, max_vocab: int = 2000) -> None:
        self.vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self.max_vocab = max_vocab
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1

    def _id(self, w: str) -> int:
        if w not in self.vocab:
            assert len(self.vocab) < self.max_vocab, "test vocab size limit exceeded"
            self.vocab[w] = len(self.vocab)
        return self.vocab[w]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self._id(w) for w in text.split()]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab.get(token, -1)

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        inv = {v: k for k, v in self.vocab.items()}
        words = []
        for i in ids:
            i = int(i)
            if skip_special_tokens and i in (self.pad_token_id, self.eos_token_id):
                continue
            words.append(inv.get(i, "<unk>"))
        return " ".join(words)
