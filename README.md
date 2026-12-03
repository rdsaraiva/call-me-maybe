*This project has been created as part of the 42 curriculum by roda-fon.*

# call me maybe

## Description

This program converts natural-language requests into JSON function calls.
It uses a small language model (Qwen/Qwen3-0.6B) through the provided `llm_sdk`.

Example:

```
"What is the sum of 2 and 3?"
    -> {"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

A small model alone often writes broken JSON or invents functions.
This project uses **constrained decoding** to stop that.
The output is always valid JSON, with a function from the list and arguments of the correct type.

## Instructions

Requirements: [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 if necessary.

```bash
make install     # install dependencies (uv sync)
make run         # run with the default files in data/input/
make lint        # flake8 + mypy
make clean       # remove caches
```

On 42 computers, keep the model and caches in goinfre:

```bash
export HF_HOME=~/goinfre/huggingface
export UV_CACHE_DIR=~/goinfre/uv-cache
export UV_PYTHON_INSTALL_DIR=~/goinfre/uv-python
```

## Example usage

```bash
uv run python -m src
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

Output (`data/output/function_calls.json`):

```json
[
  {
    "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Hello 34 I'm 233 years old",
      "regex": "([0-9]+)",
      "replacement": "NUMBERS"
    }
  }
]
```

Errors (missing file, invalid JSON, bad schema) give a clear message and exit code 1. The program does not crash.

## Algorithm explanation

The model writes one token at a time.
For each step, it gives a score (logit) to all 151,936 tokens.
Before we pick a token, we set the score of each invalid token to `-inf`.
Then we pick the highest score (greedy).
Thus the model can only write valid tokens.

The code writes the JSON structure. The model only selects the function name and the values:

```
{"name": "  fn_add_numbers  ", "parameters": {"a":  2.0  , "b":  3.0  }}
 forced     model (literal)     forced           model    forced model forced
```

- **Forced text** (`force`): encoded and added to the token list. It costs no model calls.
- **Function name and enums** (`choose_literal`): only tokens that continue one of the options are allowed. Each option ends with `"`, so the model can select `fn_add` or `fn_add_numbers`. When only one option is possible, the rest is forced without model calls.
- **Numbers** (`gen_number`): number tokens are allowed only if the text stays a valid number prefix (regex `-?\d*(\.\d*)?`). The end tokens (`,` `}`) are allowed only when the number is complete.
- **Strings** (`gen_string`): text tokens without `"` or newline. A token that starts with `"` ends the string.
- **Booleans**: a literal choice between `true` and `false`.

The vocabulary (`vocab.json`) uses the GPT-2 byte encoding (`Ġ` = space). `Vocabulary` converts it back to raw bytes, so the masks compare real bytes. The masks are calculated one time at start.

## Design decisions

- **Six small modules**: `models` (pydantic schemas), `files` (I/O and errors), `llm` (the only module that uses `llm_sdk`), `decoder` (masks and generators), `caller` (prompt and JSON assembly), `__main__` (CLI).
- **Greedy decoding**: the same input gives the same output. This makes the results reliable and easy to test.
- **The model selects the function.** There are no keyword rules.
- **`number` is always a float** (`2.0`), as the subject requires.
- **Prompt in Simplified Technical English (ASD-STE100)**: short sentences, active voice, one instruction per sentence. It has the same accuracy as a normal prompt, but 20% fewer tokens and about 10% less time.
- **Qwen3 chat template with thinking disabled** (`<think>\n\n</think>`): the model starts the JSON immediately.

## Performance analysis

| Metric | Result |
|---|---|
| Function selection | 11/11 (100%) |
| Argument extraction | 11/11 (100%) |
| Valid JSON | 100% (guaranteed by the masks) |
| Time, Mac M-series (GPU, float16) | about 11 s total |
| Time, 42 computer (CPU, float32) | about 1 min 31 s total |
| Reliability | identical output on 5 runs (Mac and 42) |

Limits: numbers stop after 20 tokens (about 20 digits) and strings after 64 tokens.
With unusual requests (e.g. "replace every digit"), the small model sometimes writes a word instead of a regex.

## Challenges faced

Most problems came from tokenization:

1. **Negative numbers**: `-5` gave `3.0`. Qwen writes `-5` as `' -'` + `'5'` (space inside the token). We forced the space before the value, so `'-'` alone had a very low score. Fix: the value writes its own space (optional space in the number patterns).
2. **Strings did not stop**: `"john"` became `"john_doe_1234..."`. The model wanted to end with `",` (quote and comma in one token), but only `"` alone was allowed. Fix: any token that starts with `"` ends the string. The same fix applies to `,` and `}` after numbers.
3. **Symbols with a space**: the replacement was `" *"`, not `"*"`. Qwen writes symbols with a leading space (`' *'` is one token). Fix: remove one leading space from generated strings.
4. **Words instead of regex**: `regex: "numbers"`. Fix: two STE instructions ("Write a regex pattern with regex syntax, not a word." / "Write a symbol, not the name of the symbol.").
5. **Different hardware**: the Mac uses float16 on GPU, the 42 computers use float32 on CPU. We ran the program on both and compared the results.

## Testing strategy

- **Edge cases for input files**: missing file, directory, no permission, invalid JSON, invalid UTF-8, wrong schema, empty lists, output path not writable. Each one gives a clear error, with no traceback.
- **Unit checks with the real model**: masks (12 checks), `pick`, `force`, `choose_literal` (prefix options, one option = 0 model calls), numbers (negative, decimal, integer), strings (stop, accents, token limit).
- **Accuracy experiment**: 17 requests (the 11 from the subject + 6 new ones), graded by running `re.sub` with the generated regex. We used it to compare prompt versions.
- **Several runs** on Mac and on a 42 computer, with output comparison.
- **Static checks**: `flake8` and `mypy` with the flags from the subject.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) and the Qwen3 chat template
- [Hugging Face: Byte-Pair Encoding tokenization](https://huggingface.co/learn/nlp-course/chapter6/5)
- Willard & Louf, [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (2023): constrained decoding
- [JSON specification](https://www.json.org/)
- [Python `re` documentation](https://docs.python.org/3/library/re.html)
- [ASD-STE100 Simplified Technical English](https://www.asd-ste100.org/)

### Use of AI

I used Claude (Anthropic) as a tutor and reviewer:

- **Concepts**: explanations of tokens, logits, BPE and constrained decoding before I wrote the code.
- **Code review**: Claude gave the goal and test cases for each function. I wrote most of the core code (`models`, `files`, `llm`, `decoder`, `caller`). Claude reviewed it, ran lint and tests, and showed the errors. `gen_value` and the final version of the number patterns in `gen_number` are based on code from Claude. I studied that code and integrated it.
- **Debugging**: analysis of the logits to find the tokenization problems in "Challenges faced".
- **Experiments**: a script (not in the repository) to compare prompt versions.
- **Setup and docs**: the first version of `__main__.py` and the Makefile, the uv workspace and mypy settings in `pyproject.toml` (I created the file with `uv init` / `uv add`; `uv.lock` is generated by uv), help with uv and pyenv on the 42 computers, the Google-style docstrings, and the first draft of this README.

I reviewed all the generated content and I can explain every part of the code.
