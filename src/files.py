"""Read the input JSON files and write the output JSON file."""

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import FunctionCall, FunctionDef, PromptItem


class InputFileError(Exception):
    """File problem with a message ready for the user."""


def read_json(path: Path) -> Any:
    """Read a JSON file; any failure becomes InputFileError."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as e:
        raise InputFileError(f"File not found: {path}") from e
    except IsADirectoryError as e:
        raise InputFileError(
            f"Expected a file but got a directory: {path}"
        ) from e
    except PermissionError as e:
        raise InputFileError(f"Permission denied: {path}") from e
    except json.JSONDecodeError as e:
        raise InputFileError(
            f"Invalid JSON in {path} (line {e.lineno}, "
            f"column {e.colno}): {e.msg}"
        ) from e
    except UnicodeDecodeError as e:
        raise InputFileError(f"File is not valid UTF-8: {path}") from e


def load_functions(path: Path) -> list[FunctionDef]:
    """Load the function definitions (non-empty list)."""
    data = read_json(path)
    if not isinstance(data, list):
        raise InputFileError(f"{path}: expected a list of functions")
    if not data:
        raise InputFileError(f"{path}: no functions defined")
    functions = []
    for index, item in enumerate(data):
        try:
            functions.append(FunctionDef.model_validate(item))
        except ValidationError as e:
            raise InputFileError(
                f"Invalid function #{index} in {path}: {e}"
            ) from e
    return functions


def load_prompts(path: Path) -> list[PromptItem]:
    """Load the prompts (an empty list is allowed)."""
    data = read_json(path)
    if not isinstance(data, list):
        raise InputFileError(f"{path}: expected a list of prompts")
    prompts = []
    for index, item in enumerate(data):
        try:
            prompts.append(PromptItem.model_validate(item))
        except ValidationError as e:
            raise InputFileError(
                f"Invalid prompt #{index} in {path}: {e}"
            ) from e
    return prompts


def write_results(path: Path, calls: list[FunctionCall]) -> None:
    """Write the results as JSON, creating folders if needed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                [call.model_dump() for call in calls],
                file,
                indent=2,
                ensure_ascii=False,
            )
    except OSError as e:
        raise InputFileError(f"Cannot write output file: {path}") from e
