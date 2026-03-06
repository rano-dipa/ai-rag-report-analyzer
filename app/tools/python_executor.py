import io
import contextlib
import math
import re


MAX_CODE_LENGTH = 1000


def clean_code(code: str) -> str:
    """
    Remove markdown formatting such as ```python blocks.
    """

    code = code.strip()

    code = re.sub(r"```python", "", code)
    code = re.sub(r"```", "", code)

    return code.strip()


def execute_python(code: str):
    """
    Executes LLM-generated Python code in a restricted environment.

    Expected pattern from LLM:
        start = ...
        target = ...
        years = ...
        result = ...

    The executor returns:
        1️⃣ value of variable `result`
        2️⃣ printed output
        3️⃣ execution status
    """

    if not code:
        return "No code provided."

    code = clean_code(code)

    if len(code) > MAX_CODE_LENGTH:
        return "Execution blocked: code too long."

    # restricted globals
    safe_globals = {
        "__builtins__": {
            "abs": abs,
            "min": min,
            "max": max,
            "round": round,
            "sum": sum
        },
        "math": math
    }

    local_vars = {}

    output_buffer = io.StringIO()

    try:

        with contextlib.redirect_stdout(output_buffer):
            exec(code, safe_globals, local_vars)

        # preferred result variable
        if "result" in local_vars:
            return local_vars["result"]

        # fallback printed output
        printed = output_buffer.getvalue().strip()

        if printed:
            return printed

        return "Execution completed (no result variable)."

    except SyntaxError as e:
        return f"Python syntax error: {e}"

    except Exception as e:
        return f"Execution error: {str(e)}"