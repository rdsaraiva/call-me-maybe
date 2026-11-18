"""Pydantic models: function definitions, prompts, CLI args, results."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

ParamType = Literal["string", "number", "integer", "boolean"]


class ParamSpec(BaseModel):
    """Type description of one parameter, e.g. {"type": "number"}.

    Attributes:
        type: JSON type of the value.
        enum: Optional list of allowed values.
    """

    type: ParamType
    enum: list[str] | None = None


class FunctionDef(BaseModel):
    """One entry of functions_definition.json.

    Attributes:
        name: Function name, e.g. "fn_add_numbers".
        description: What the function does (shown to the model).
        parameters: Parameter name -> its type description.
        returns: Type description of the return value.
    """

    name: str
    description: str
    parameters: dict[str, ParamSpec]
    returns: ParamSpec


class PromptItem(BaseModel):
    """One entry of function_calling_tests.json.

    Attributes:
        prompt: Natural-language request to translate.
    """

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file.

    Attributes:
        prompt: The original request.
        name: Name of the chosen function.
        parameters: Argument name -> generated value.
    """

    prompt: str
    name: str
    parameters: dict[str, str | float | int | bool]


class Args(BaseModel):
    """Command-line arguments.

    Attributes:
        functions_definition: Path to the function definitions file.
        input: Path to the prompts file.
        output: Path where the results are written.
    """

    functions_definition: Path
    input: Path
    output: Path
