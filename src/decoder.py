"""Constrained decoding: mask logits, generate typed values.

Convention: the generators never append the token that ends a value
(closing quote, comma, brace). The caller forces whatever comes next.
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.llm import LLM
from src.models import ParamSpec

Value = str | float | int | bool


class Decoder(BaseModel):
    """Chooses tokens with the model, but only among allowed ones.

    Attributes:
        llm: The model and its vocabulary.
        string_mask: Tokens allowed inside a JSON string (no quote,
            no backslash, no control bytes).
        number_mask: Tokens made only of number characters (0-9 . -).
        end_mask: Tokens that may end a number (start with , } or space).
        quote_mask: Tokens that close a string (start with a quote).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: LLM
    string_mask: NDArray[np.bool_]
    number_mask: NDArray[np.bool_]
    end_mask: NDArray[np.bool_]
    quote_mask: NDArray[np.bool_]

    @classmethod
    def build(cls, llm: LLM) -> "Decoder":
        """Precompute all masks once.

        Args:
            llm: Loaded model.

        Returns:
            Ready-to-use decoder.
        """
        raise NotImplementedError

    def pick(self, ids: list[int], allowed: NDArray[np.bool_]) -> int:
        """One model call: best-scoring token among the allowed ones.

        Args:
            ids: Sequence so far (not modified).
            allowed: Mask of allowed token ids.

        Returns:
            The chosen token id (greedy).
        """
        raise NotImplementedError

    def force(self, ids: list[int], text: str) -> None:
        """Append text to the sequence without calling the model.

        Args:
            ids: Sequence to extend in place.
            text: Fixed text, e.g. '{"name": "'.
        """
        raise NotImplementedError

    def choose_literal(self, ids: list[int], options: list[str]) -> str:
        """Let the model pick one of the options (function name, enum...).

        Only tokens that are a prefix of what remains of some option are
        allowed. Stops when a single option is left (rest is forced).

        Args:
            ids: Sequence to extend in place.
            options: Possible values.

        Returns:
            The chosen option.
        """
        raise NotImplementedError

    def gen_number(self, ids: list[int], integer: bool) -> float | int:
        """Generate a JSON number token by token.

        Args:
            ids: Sequence to extend in place.
            integer: If True, no decimal point is allowed.

        Returns:
            int if integer, else float (always float: 2.0, not 2).
        """
        raise NotImplementedError

    def gen_string(self, ids: list[int], max_tokens: int = 64) -> str:
        """Generate the content of a JSON string (opening quote forced).

        Args:
            ids: Sequence to extend in place.
            max_tokens: Safety limit against endless strings.

        Returns:
            The string content, without quotes.
        """
        raise NotImplementedError

    def gen_value(self, ids: list[int], spec: ParamSpec) -> Value:
        """Generate one argument according to its type.

        Args:
            ids: Sequence to extend in place.
            spec: Type of the argument.

        Returns:
            The generated value with the right Python type.
        """
        raise NotImplementedError
