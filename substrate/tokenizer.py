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
            # a model directory (models/Qwen3-0.6B) is accepted for its tokenizer
            if os.path.isdir(path):
                path = os.path.join(path, "tokenizer.json")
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
        # Document terminator. Substrate inserts EOS *by id* (never through
        # text), so any tokenizer's own end-of-text token will do: <eos> for
        # the project's own BPEs, <|endoftext|> or <|im_end|> for Qwen-family
        # ones. Hard-coding "<eos>" instead would silently take the old
        # fallback - len(vocab)-1, an arbitrary late id - and use a random word
        # as the document boundary on a foreign tokenizer. The candidate order
        # matters: 151643 must win over 151645, or every document boundary in
        # the training stream becomes "end of conversation".
        self.eos_id = self._find_id(("<eos>", "<|endoftext|>", "<|im_end|>"))
        # Nothing in the stack inserts a BOS, so this is derived rather than
        # guessed: "<s>" is an ordinary TEXT token in some vocabularies (it is
        # in Qwen's), which would plant a word at the start of every document.
        self.bos_id = self._find_id(("<bos>",), default=self.eos_id)
        self.eos_token = self._id_token(self.eos_id)
        self.vocab_size = len(self._vocab)

    def _id_token(self, token_id: int) -> str:
        """The surface string of an id (for messages); '' if unknown."""
        for name, i in self._vocab.items():
            if i == token_id:
                return name
        return ""

    def _find_id(self, candidates, default: int = None) -> int:
        """First of `candidates` present in the vocab (a `tokenizers` vocab
        includes its registered specials), else `default`, else raise - a
        tokenizer with no usable document terminator should fail here, not
        silently in the middle of a run."""
        for name in candidates:
            if name in self._vocab:
                return self._vocab[name]
        if default is not None:
            return default
        raise ValueError(
            "tokenizer has no usable document terminator (looked for "
            + ", ".join(repr(c) for c in candidates) + "). Register one, or "
            "point the config at a tokenizer that has one.")

    def encode(self, text: str) -> np.ndarray:
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return np.asarray(ids, dtype=np.int64)

    def decode(self, ids) -> str:
        return self.tok.decode(list(int(i) for i in ids), skip_special_tokens=True)
