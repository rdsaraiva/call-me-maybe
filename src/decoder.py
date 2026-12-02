"""Constrained decoding: mask logits, generate typed values.

gen_number/gen_string never append their closing token; gen_value
writes a complete JSON value (with the leading space and quotes).
"""

import json
import re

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
        quote_mask = llm.vocab.mask_where(lambda b: b.startswith(b'"'))
        end_mask = llm.vocab.mask_where(
            lambda b: b.startswith((b",", b"}"))
        )
        string_mask = llm.vocab.mask_where(
            lambda b: bool(b) and b'"' not in b and b"\n" not in b
        )
        number_mask = llm.vocab.mask_where(
            lambda b: (bool(b) and all(c in b"0123456789.- " for c in b))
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
        targets = [op.encode() + b'"' for op in options]
        t = b""
        while True:
            candidates = [a for a in targets if a.startswith(t)]
            if len(candidates) == 1:
                target = candidates[0]
                missing = target[len(t):-1].decode()
                if missing:
                    self.force(ids, missing)
                return target[:-1].decode()
            mask = np.zeros(len(self.llm.vocab.id_to_bytes), dtype=bool)
            for cand in candidates:
                rest = cand[len(t):]
                for tid in self.llm.vocab.tokens_prefixing(rest):
                    tb = self.llm.vocab.id_to_bytes[tid]
                    if tb == b'"' or b'"' not in tb:
                        mask[tid] = True
            tok = self.pick(ids, mask)
            tb = self.llm.vocab.id_to_bytes[tok]
            if tb == b'"':
                return t.decode()
            else:
                ids.append(tok)
                t += tb

    def gen_number(self, ids: list[int], integer: bool) -> float | int:
        """Generate a number (float unless integer=True)."""
        t = b""
        if integer:
            complete, prefix = rb" ?-?\d+", rb" ?-?\d*"
        else:
            complete = rb" ?-?\d+(\.\d+)?"
            prefix = rb" ?-?\d*(\.\d*)?"
        for _ in range(20):
            mask = np.zeros(len(self.llm.vocab.id_to_bytes), dtype=bool)
            for tid in np.nonzero(self.number_mask)[0]:
                tb = self.llm.vocab.id_to_bytes[tid]
                if re.fullmatch(prefix, t + tb):
                    mask[tid] = True
            if re.fullmatch(complete, t):
                mask = mask | self.end_mask
            tok = self.pick(ids, mask)
            tb = self.llm.vocab.id_to_bytes[tok]
            if self.end_mask[tok]:
                break
            else:
                ids.append(tok)
                t += tb
        if not re.fullmatch(complete, t):
            t = b"0"
        if integer:
            return int(t)
        else:
            return float(t)

    def gen_string(self, ids: list[int], max_tokens: int = 64) -> str:
        """Generate the content of a JSON string."""
        t = b""
        mask = self.string_mask | self.quote_mask
        for _ in range(max_tokens):
            tok = self.pick(ids, mask)
            tb = self.llm.vocab.id_to_bytes[tok]
            if self.quote_mask[tok]:
                break
            else:
                ids.append(tok)
                t += tb
        text = t.decode(errors="ignore")
        if text.startswith(" "):
            text = text[1:]
        try:
            unescaped: str = json.loads('"' + text + '"')
            return unescaped
        except json.JSONDecodeError:
            return text

    def gen_value(self, ids: list[int], spec: ParamSpec) -> Value:
        """Write one complete JSON value according to its type."""
        if spec.enum:
            self.force(ids, ' "')
            choice = self.choose_literal(ids, spec.enum)
            self.force(ids, '"')
            return choice
        if spec.type == "number":
            return float(self.gen_number(ids, integer=False))
        if spec.type == "integer":
            return self.gen_number(ids, integer=True)
        if spec.type == "boolean":
            word = self.choose_literal(ids, [" true", " false"])
            return word.strip() == "true"
        self.force(ids, ' "')
        text = self.gen_string(ids)
        self.force(ids, '"')
        return text
