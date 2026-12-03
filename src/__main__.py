"""Entry point: parse arguments, run everything, never crash."""

import argparse
import sys
from pathlib import Path

from src.llm import LLM
from src.caller import FunctionCaller
from src.decoder import Decoder
from src.files import (
    InputFileError,
    load_functions,
    load_prompts,
    write_results,
)
from src.models import Args, FunctionCall

DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calls.json")


def parse_args(argv: list[str] | None = None) -> Args:
    """Read --functions_definition, --input and --output.

    Args:
        argv: Arguments (None = sys.argv).

    Returns:
        The parsed paths.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural-language prompts into function calls.",
    )
    parser.add_argument(
        "--functions_definition", type=Path, default=DEFAULT_FUNCTIONS
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ns = parser.parse_args(argv)
    return Args(
        functions_definition=ns.functions_definition,
        input=ns.input,
        output=ns.output,
    )


def run(args: Args) -> None:
    """Load the inputs, process every prompt, write the output.

    Args:
        args: Paths from the command line.
    """
    functions = load_functions(args.functions_definition)
    prompts = load_prompts(args.input)
    qwen = LLM.load()
    bl = Decoder.build(qwen)
    fc = FunctionCaller(decoder=bl, functions=functions)
    calls: list[FunctionCall] = []
    for item in prompts:
        calls.append(fc.call(item))
    write_results(args.output, calls)
    print(f"Output written to {args.output}")


def main() -> int:
    """Run the program. Errors become messages.

    Returns:
        The exit code (0 = success).
    """
    try:
        run(parse_args())
    except InputFileError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
