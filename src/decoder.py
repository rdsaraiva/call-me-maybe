"""Constrained decoding: mask logits, generate typed values.

Generators never append the closing token; the caller forces it.
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.llm import LLM
from src.models import ParamSpec

Value = str | float | int | bool


class Decoder(BaseModel):
    """Picks tokens with the model, only among allowed ones."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: LLM
    string_mask: NDArray[np.bool_]
    number_mask: NDArray[np.bool_]
    end_mask: NDArray[np.bool_]
    quote_mask: NDArray[np.bool_]

    @classmethod
    def build(cls, llm: LLM) -> "Decoder":
        """Precompute the masks once."""
        quote_mask = llm.vocab.mask_where(lambda b: b == b'"')
        end_mask = llm.vocab.mask_where(lambda b: b in (b",", b"}"))
        string_mask = llm.vocab.mask_where(
            lambda b: bool(b) and b'"' not in b and b"\n" not in b
        )
        number_mask = llm.vocab.mask_where(
            lambda b: (bool(b) and all(c in b"0123456789.-" for c in b))
        )
        return cls(
            llm=llm,
            quote_mask=quote_mask,
            end_mask=end_mask,
            string_mask=string_mask,
            number_mask=number_mask
        )

    def pick(self, ids: list[int], allowed: NDArray[np.bool_]) -> int:
        """One model call: best allowed token (greedy)."""
        scores = self.llm.next_logits(ids)
        masked = np.where(allowed, scores, -np.inf)
        return int(np.argmax(masked))

    def force(self, ids: list[int], text: str) -> None:
        """Append text to ids without calling the model."""
        converted = self.llm.encode(text)
        ids.extend(converted)

    def choose_literal(self, ids: list[int], options: list[str]) -> str:
        """Let the model pick one of the options."""
        raise NotImplementedError

    def gen_number(self, ids: list[int], integer: bool) -> float | int:
        """Generate a number (float unless integer=True)."""
        raise NotImplementedError

    def gen_string(self, ids: list[int], max_tokens: int = 64) -> str:
        """Generate the content of a JSON string."""
        raise NotImplementedError

    def gen_value(self, ids: list[int], spec: ParamSpec) -> Value:
        """Generate one argument according to its type."""
        raise NotImplementedError
