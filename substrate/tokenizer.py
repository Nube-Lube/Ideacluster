"""Tokenizer wrapper: loads a `tokenizers` BPE from tokenizer.json.
Falls back to a char-level tokenizer if the file is missing (smoke path).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np


class Tok:
    def __init__(self, path_or_hf: str):
        from tokenizers import Tokenizer
        if path_or_hf.startswith("hf:"):
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(path_or_hf[3:], filename="tokenizer.json")
        else:
            path = path_or_hf
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"tokenizer not found: {path}. Run scripts/train_bpe.py (see README)."
            )
        self.tok = Tokenizer.from_file(path)
        # Literal "<eos>"/"<bos>" inside a document (e.g. NLP code with
        # START_TAG = "<eos>") must stay plain text. By default `tokenizers`
        # maps them to the special ids, planting fake document boundaries
        # mid-text. Real EOS/BOS are inserted by id (eos_id/bos_id), never
        # through text, so nothing relies on the default.
        self.tok.encode_special_tokens = True
        self._vocab = self.tok.get_vocab()
        self.eos_id = self._special_id("<eos>", default=len(self._vocab) - 1)
        self.bos_id = self._special_id("<bos>", default=0)
        self.vocab_size = len(self._vocab)

    def _special_id(self, tok_str: str, default: int) -> int:
        if tok_str in self._vocab:
            return self._vocab[tok_str]
        return default

    def encode(self, text: str) -> np.ndarray:
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return np.asarray(ids, dtype=np.int64)

    def decode(self, ids) -> str:
        return self.tok.decode(list(int(i) for i in ids), skip_special_tokens=True)
