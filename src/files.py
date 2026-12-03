"""Read the input JSON files and write the output JSON file."""

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import FunctionCall, FunctionDef, PromptItem


class InputFileError(Exception):
    """File problem with a message ready for the user."""


def read_json(path: Path) -> Any:
    """Read a JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed JSON data.

    Raises:
        InputFileError: The file cannot be read or is invalid.
    """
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
    """Load and validate the function definitions.

    Args:
        path: functions_definition.json file.

    Returns:
        A non-empty list of functions.

    Raises:
        InputFileError: The file cannot be read or is invalid.
    """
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
    """Load and validate the prompts.

    Args:
        path: function_calling_tests.json file.

    Returns:
        The list of prompts (can be empty).

    Raises:
        InputFileError: The file cannot be read or is invalid.
    """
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
    """Write the results as JSON. Create the folders if necessary.

    Args:
        path: Output file.
        calls: Results to write.

    Raises:
        InputFileError: The file cannot be written.
    """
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
