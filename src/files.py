"""Read the input JSON files and write the output JSON file."""

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import FunctionCall, FunctionDef, PromptItem


class InputFileError(Exception):
    """Input/output problem with a message ready to show to the user."""


def read_json(path: Path) -> Any:
    """Open a file and parse its JSON content.

    Args:
        path: File to read (UTF-8).

    Returns:
        The parsed JSON value.

    Raises:
        InputFileError: File missing, is a directory, no permission,
            invalid JSON (include line/column) or not valid UTF-8.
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
    """Load and validate the function definitions file.

    Args:
        path: Path to functions_definition.json.

    Returns:
        The validated function definitions (at least one).

    Raises:
        InputFileError: Not a list, empty list, or an entry fails
            validation (say which index).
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
    """Load and validate the prompts file.

    Args:
        path: Path to function_calling_tests.json.

    Returns:
        The validated prompts (may be empty).

    Raises:
        InputFileError: Not a list, or an entry fails validation.
    """
    data = read_json(path)
    if not isinstance(data, list):
        raise InputFileError(f"{path}: expected a list of prompt")
    prompt = []
    for index, item in enumerate(data):
        try:
            prompt.append(PromptItem.model_validate(item))
        except ValidationError as e:
            raise InputFileError(
                f"Invalid prompt #{index} in {path}: {e}"
            ) from e
    return prompt


def write_results(path: Path, calls: list[FunctionCall]) -> None:
    """Write the results as a JSON array, creating parent folders.

    Args:
        path: Output file path.
        calls: Results to write, in input order.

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
