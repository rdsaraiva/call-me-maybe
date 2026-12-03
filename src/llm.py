"""The model (llm_sdk wrapper) and its vocabulary (id <-> text)."""

import json
from collections.abc import Callable
from typing import Any

import numpy as np
from llm_sdk import Small_LLM_Model
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict


def byte_decoder() -> dict[str, int]:
    """Map vocab characters back to bytes ('Ġ' -> 32, 'Ċ' -> 10).

    Returns:
        A dict from each vocab character to its byte value.
    """
    pretty = (list(range(ord("!"), ord("~") + 1))
              + list(range(ord("¡"), ord("¬") + 1))
              + list(range(ord("®"), ord("ÿ") + 1)))
    result: dict[str, int] = {}
    n = 0
    for b in range(256):
        if b in pretty:
            result[chr(b)] = b
        else:
            result[chr(256 + n)] = b
            n += 1
    return result


class Vocabulary(BaseModel):
    """Lookup tables between token ids and their bytes."""

    id_to_bytes: list[bytes]
    bytes_to_ids: dict[bytes, list[int]]
    max_token_len: int

    @classmethod
    def from_file(cls, path: str, size: int) -> "Vocabulary":
        """Build the vocabulary from vocab.json.

        Args:
            path: Path to vocab.json.
            size: Number of logits (ids without text stay empty).

        Returns:
            The vocabulary.
        """
        dec = byte_decoder()
        with open(path, "r", encoding="utf-8") as file:
            vocab = json.load(file)
        id_to_bytes = [b""] * size
        for token, token_id in vocab.items():
            id_to_bytes[token_id] = bytes(dec[c] for c in token)
        bytes_to_ids: dict[bytes, list[int]] = {}
        for i, b in enumerate(id_to_bytes):
            bytes_to_ids.setdefault(b, []).append(i)
        max_token_len = max(len(b) for b in id_to_bytes)
        return cls(
            id_to_bytes=id_to_bytes,
            bytes_to_ids=bytes_to_ids,
            max_token_len=max_token_len,
        )

    def tokens_prefixing(self, target: bytes) -> list[int]:
        """Find the tokens that are a prefix of target.

        Args:
            target: Bytes to match.

        Returns:
            The ids of the matching tokens.
        """
        result: list[int] = []
        for end in range(1, min(len(target), self.max_token_len) + 1):
            result.extend(self.bytes_to_ids.get(target[:end], []))
        return result

    def mask_where(
        self, predicate: Callable[[bytes], bool]
    ) -> NDArray[np.bool_]:
        """Build a boolean mask over all tokens.

        Args:
            predicate: Test applied to the bytes of each token.

        Returns:
            An array with True where the predicate is true.
        """
        arr = np.zeros(len(self.id_to_bytes), dtype=bool)
        for pos, token_bytes in enumerate(self.id_to_bytes):
            if predicate(token_bytes):
                arr[pos] = True
        return arr


class LLM(BaseModel):
    """The only object that talks to llm_sdk."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Any
    vocab: Vocabulary

    @classmethod
    def load(cls, model_name: str = "Qwen/Qwen3-0.6B") -> "LLM":
        """Load the model and its vocabulary.

        Args:
            model_name: Hugging Face model name.

        Returns:
            The loaded LLM.
        """
        model = Small_LLM_Model(model_name)
        path = model.get_path_to_vocab_file()
        size = len(model.get_logits_from_input_ids([0]))
        vocab = Vocabulary.from_file(path, size)
        return cls(model=model, vocab=vocab)

    def encode(self, text: str) -> list[int]:
        """Convert text to token ids.

        Args:
            text: Text to encode.

        Returns:
            A flat list of token ids.
        """
        ids = self.model.encode(text)
        res: list[int] = ids.tolist()[0]
        return res

    def next_logits(self, ids: list[int]) -> NDArray[np.float32]:
        """Get the score of every possible next token (one model call).

        Args:
            ids: Token ids written so far.

        Returns:
            The logits, one per token.
        """
        res = self.model.get_logits_from_input_ids(ids)
        arr = np.array(res, dtype=np.float32)
        return arr
