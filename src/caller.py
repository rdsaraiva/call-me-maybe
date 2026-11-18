"""Build the prompt and turn one request into one FunctionCall."""

from pydantic import BaseModel

from src.decoder import Decoder
from src.models import FunctionCall, FunctionDef, PromptItem


def build_prompt(functions: list[FunctionDef], request: str) -> str:
    """Write the text given to the model before the JSON answer.

    Qwen3 chat format: system message listing the functions, user
    message with the request, then an assistant turn with thinking
    disabled.

    Args:
        functions: Available functions (name, description, parameters).
        request: The user's natural-language request.

    Returns:
        The full prompt text.
    """
    raise NotImplementedError


class FunctionCaller(BaseModel):
    """Translates requests into function calls.

    Attributes:
        decoder: Constrained decoder.
        functions: Available functions.
    """

    decoder: Decoder
    functions: list[FunctionDef]

    def call(self, item: PromptItem) -> FunctionCall:
        """Process one request.

        Steps: build prompt -> force '{"name": "' -> choose_literal over
        the function names -> for each parameter, force its key and
        gen_value -> assemble the FunctionCall.

        Args:
            item: The request.

        Returns:
            The function call (name chosen by the model).
        """
        raise NotImplementedError
