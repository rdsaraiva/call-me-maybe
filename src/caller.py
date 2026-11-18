"""Build the prompt and turn one request into one FunctionCall."""

from pydantic import BaseModel

from src.decoder import Decoder
from src.models import FunctionCall, FunctionDef, PromptItem


def build_prompt(functions: list[FunctionDef], request: str) -> str:
    """Text given to the model: functions + request."""
    raise NotImplementedError


class FunctionCaller(BaseModel):
    """Turns requests into function calls."""

    decoder: Decoder
    functions: list[FunctionDef]

    def call(self, item: PromptItem) -> FunctionCall:
        """Process one request into one FunctionCall."""
        raise NotImplementedError
