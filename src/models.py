"""Pydantic models: function definitions, prompts, CLI args, results."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

ParamType = Literal["string", "number", "integer", "boolean"]


class ParamSpec(BaseModel):
    """Type of one parameter, e.g. {"type": "number"}."""

    type: ParamType
    enum: list[str] | None = None


class FunctionDef(BaseModel):
    """One function from functions_definition.json."""

    name: str
    description: str
    parameters: dict[str, ParamSpec]
    returns: ParamSpec


class PromptItem(BaseModel):
    """One request from function_calling_tests.json."""

    prompt: str


class FunctionCall(BaseModel):
    """One result: prompt, chosen function and its arguments."""

    prompt: str
    name: str
    parameters: dict[str, str | float | int | bool]


class Args(BaseModel):
    """Command-line paths: definitions, input and output."""

    functions_definition: Path
    input: Path
    output: Path
