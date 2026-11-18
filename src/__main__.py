"""Entry point: parse arguments, run everything, never crash."""

import argparse
import sys
from pathlib import Path

from src.files import (
    InputFileError,
    load_functions,
    load_prompts,
    write_results,
)
from src.models import Args, FunctionCall, ParamSpec

DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calls.json")


def parse_args(argv: list[str] | None = None) -> Args:
    """Read --functions_definition, --input and --output."""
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


def fake_value(spec: ParamSpec) -> str | float | int | bool:
    """Dummy value of the right type (temporary)."""
    if spec.enum:
        return spec.enum[0]
    defaults: dict[str, str | float | int | bool] = {
        "string": "",
        "number": 0.0,
        "integer": 0,
        "boolean": False,
    }
    return defaults[spec.type]


def run(args: Args) -> None:
    """Load inputs, process every prompt, write the output."""
    functions = load_functions(args.functions_definition)
    prompts = load_prompts(args.input)
    calls: list[FunctionCall] = []
    for item in prompts:
        fn = functions[0]
        calls.append(
            FunctionCall(
                prompt=item.prompt,
                name=fn.name,
                parameters={
                    name: fake_value(spec)
                    for name, spec in fn.parameters.items()
                },
            )
        )
    write_results(args.output, calls)
    print(f"Output written to {args.output}")


def main() -> int:
    """Run the program; errors become messages. Returns exit code."""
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
