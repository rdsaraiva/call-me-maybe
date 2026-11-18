"""The model (llm_sdk wrapper) and its vocabulary (id <-> text)."""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict


def byte_decoder() -> dict[str, int]:
    """Build the inverse of GPT-2's bytes_to_unicode table.

    vocab.json stores bytes as printable characters (space -> "Ġ",
    newline -> "Ċ"). This maps each such character back to its byte.

    Returns:
        Character -> byte value (0-255).
    """
    raise NotImplementedError


class Vocabulary(BaseModel):
    """Token id <-> bytes lookup tables built from vocab.json.

    Attributes:
        id_to_bytes: Bytes of each token id (b"" for ids not in the
            file, e.g. special or padding tokens: never allowed).
        bytes_to_ids: Bytes -> token ids with exactly those bytes.
        max_token_len: Length in bytes of the longest token.
    """

    id_to_bytes: list[bytes]
    bytes_to_ids: dict[bytes, list[int]]
    max_token_len: int

    @classmethod
    def from_file(cls, path: str, size: int) -> "Vocabulary":
        """Load vocab.json and build the lookup tables.

        Args:
            path: Path returned by get_path_to_vocab_file().
            size: Number of logits the model returns (can be larger
                than the vocabulary because of padding).

        Returns:
            The vocabulary.
        """
        raise NotImplementedError

    def tokens_prefixing(self, target: bytes) -> list[int]:
        """Find the tokens whose bytes are a non-empty prefix of target.

        Look up each prefix of target (up to max_token_len) in
        bytes_to_ids instead of scanning the whole vocabulary.

        Args:
            target: What still has to be written.

        Returns:
            Token ids that can be the next step towards target.
        """
        raise NotImplementedError

    def mask_where(
        self, predicate: Callable[[bytes], bool]
    ) -> NDArray[np.bool_]:
        """Build a boolean mask over all token ids.

        Args:
            predicate: Called with each token's bytes.

        Returns:
            Array of length len(id_to_bytes); True where predicate holds.
        """
        raise NotImplementedError


class LLM(BaseModel):
    """The only object that talks to llm_sdk.

    Attributes:
        model: The llm_sdk.Small_LLM_Model instance.
        vocab: Its vocabulary.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Any
    vocab: Vocabulary

    @classmethod
    def load(cls, model_name: str = "Qwen/Qwen3-0.6B") -> "LLM":
        """Load the model and build its vocabulary.

        Args:
            model_name: Hugging Face model id.

        Returns:
            Ready-to-use LLM.
        """
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        """Turn text into token ids (flat list, not a 2-D tensor).

        Args:
            text: Text to tokenize.

        Returns:
            Token ids.
        """
        raise NotImplementedError

    def next_logits(self, ids: list[int]) -> NDArray[np.float32]:
        """Score every possible next token.

        Args:
            ids: Whole sequence so far (the SDK has no memory).

        Returns:
            One score per token id.
        """
        raise NotImplementedError
