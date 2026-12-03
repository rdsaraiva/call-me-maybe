"""Build the prompt and turn one request into one FunctionCall."""

from pydantic import BaseModel

from src.decoder import Decoder, Value
from src.models import FunctionCall, FunctionDef, PromptItem

INSTRUCTIONS = (
    "Select one function from the list to solve the user request.\n"
    "Extract all parameter values from the request.\n"
    "Copy the values from the request.\n"
    "Do not change the case of names.\n"
    "Write a regex pattern with regex syntax, not a word.\n"
    "Write a symbol, not the name of the symbol.\n"
)


def describe(fn: FunctionDef) -> str:
    """Format one function as a single line.

    Args:
        fn: The function definition.

    Returns:
        A line like "- name(a: number): description".
    """
    params = ", ".join(
        f"{name}: {spec.type}" for name, spec in fn.parameters.items()
    )
    return f"- {fn.name}({params}): {fn.description}"


def build_prompt(functions: list[FunctionDef], request: str) -> str:
    """Build the prompt for the model (Qwen3 chat format).

    Args:
        functions: Available functions.
        request: Text from the user.

    Returns:
        The full prompt text.
    """
    formatted_functions = "\n".join(describe(fn) for fn in functions)
    return (
        f"<|im_start|>system\n"
        f"{INSTRUCTIONS}\n"
        f"Functions:\n"
        f"{formatted_functions}<|im_end|>\n"
        f"<|im_start|>user\n"
        f"{request}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"<think>\n\n"
        f"</think>\n\n"
    )


class FunctionCaller(BaseModel):
    """Turns requests into function calls."""

    decoder: Decoder
    functions: list[FunctionDef]

    def call(self, item: PromptItem) -> FunctionCall:
        """Convert one request into one function call.

        Args:
            item: The request.

        Returns:
            The function call.
        """
        prompt = build_prompt(self.functions, item.prompt)
        d = self.decoder
        ids = d.llm.encode(prompt)
        name_fn = [func.name for func in self.functions]
        d.force(ids, '{"name": "')
        name = d.choose_literal(ids, name_fn)
        fn = next(p for p in self.functions if p.name == name)
        d.force(ids, '", "parameters": {')
        params: dict[str, Value] = {}
        for i, (pname, spec) in enumerate(fn.parameters.items()):
            if i != 0:
                d.force(ids, ", ")
            d.force(ids, f'"{pname}":')
            params[pname] = d.gen_value(ids, spec)
        d.force(ids, "}}")
        return FunctionCall(prompt=item.prompt, name=name, parameters=params)
