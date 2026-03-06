import os
import json
import time
import re
from typing import Dict, Any, Optional, Tuple

from app.agent import tools

try:
    from app.llm.gemini_llm import generate_response
except Exception:
    try:
        from app.llm.local_llm import generate_response
    except Exception:
        def generate_response(prompt: str) -> str:
            raise RuntimeError("No LLM configured.")


LOG_PATH = "logs/llm_trace.jsonl"
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)


def _log_trace(entry: Dict[str, Any]) -> None:
    try:
        with open(LOG_PATH, "a", encoding="utf8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def _parse_llm_answer(text: str) -> Tuple[str, Optional[str]]:

    if not text:
        return "", None

    ans_match = re.search(r'Answer:\s*(.+?)(?:\nSource:|\Z)', text, re.S | re.I)
    src_match = re.search(r'Source:\s*Page\s*(\d+)', text, re.I)

    if ans_match:
        answer = ans_match.group(1).strip()
    else:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        answer = lines[0] if lines else ""

    source = None

    if src_match:
        source = f"Page {src_match.group(1)}"

    if not source:
        page_match = re.search(r'\(Page\s*(\d+)\)', text, re.I)
        if page_match:
            source = f"Page {page_match.group(1)}"

    return answer, source


def _fix_page_format_in_sentence(answer: str) -> str:

    if not answer:
        return answer

    if "Page" in answer and "(" not in answer:

        m = re.search(r"(Page\s*\d+)", answer)

        if m:
            page_tag = m.group(1)
            cleaned = answer.replace(page_tag, "").strip(" :,-")
            return f"{cleaned} ({page_tag})"

    return answer


PROMPT_TEMPLATE = """
You are answering questions about the report
"State of the Cyber Security Sector in Ireland 2022".

Use ONLY the provided context blocks.

Rules:
- Do not use outside knowledge
- Do not guess numbers
- If the answer is not present reply exactly:
"The information is not present in the provided document."

For normal questions return one sentence with page citation.

Example:
There are 7,351 cyber security professionals working across Ireland's cyber security sector (Page 17).

If the question requires calculation:

1. Identify the correct formula
2. Extract numeric values from the context
3. Write Python code
4. Store the final value in variable `result`

Return ONLY Python code.

Example:

baseline = 8086
target = 17000
years = 8
result = (target / baseline) ** (1 / years) - 1

Context:
{context}

Question:
{query}

Answer:
"""


def retrieval_node(state: Dict[str, Any]) -> Dict[str, Any]:

    query = state.get("query", "")

    try:
        context = tools.retrieval_tool(query)
    except Exception as e:
        context = ""
        state["retrieval_error"] = str(e)

    return {
        "query": query,
        "context": context
    }


def reasoning_node(state: Dict[str, Any]) -> Dict[str, Any]:

    query = state.get("query", "")
    context = state.get("context", "")

    if not context:
        context = tools.retrieval_tool(query)

    blocks = context.split("\n\n")
    trimmed_context = "\n\n".join(blocks[:5])

    prompt = PROMPT_TEMPLATE.format(
        context=trimmed_context,
        query=query
    )

    llm_out = generate_response(prompt)

    _log_trace({
        "ts": time.time(),
        "stage": "reasoning",
        "query": query,
        "context": trimmed_context,
        "llm_output": llm_out
    })

    print("\n--- LLM RAW OUTPUT ---\n", llm_out)

    answer_text, source = _parse_llm_answer(llm_out)

    return {
        "query": query,
        "context": trimmed_context,
        "llm_output": llm_out,
        "answer_text": answer_text,
        "source": source
    }


def python_node(state):

    llm_out = state.get("llm_output", "")
    query = state.get("query", "")

    if "result =" not in llm_out and "```python" not in llm_out:
        return state

    exec_resp = tools.python_tool(llm_out)

    if isinstance(exec_resp, dict) and exec_resp.get("success"):

        result_value = exec_resp.get("result")

        prompt = f"""
User question:
{query}

Computed result:
{result_value}

Write one short sentence explaining the result.
"""

        final_text = generate_response(prompt)

        return {
            "query": query,
            "context": state.get("context"),
            "llm_output": llm_out,
            "answer_text": final_text,
            "source": state.get("source")
        }

    err = exec_resp.get("error") if isinstance(exec_resp, dict) else str(exec_resp)

    repair_prompt = f"""
The Python code failed.

Error:
{err}

Code:
{llm_out}

Rewrite correct Python code.
Return only Python code.
"""

    repaired_code = generate_response(repair_prompt)

    retry = tools.python_tool(repaired_code)

    if isinstance(retry, dict) and retry.get("success"):

        result_value = retry.get("result")

        prompt = f"""
Question:
{query}

Result:
{result_value}

Explain the result in one sentence.
"""

        final_text = generate_response(prompt)

        return {
            "query": query,
            "context": state.get("context"),
            "llm_output": repaired_code,
            "answer_text": final_text,
            "source": state.get("source")
        }

    fallback_prompt = f"""
The calculation failed.

Question:
{query}

Try to compute the answer directly and return the result in one sentence.
"""

    fallback_answer = generate_response(fallback_prompt)

    return {
        "query": query,
        "context": state.get("context"),
        "llm_output": llm_out,
        "answer_text": fallback_answer,
        "source": state.get("source")
    }


def answer_node(state: Dict[str, Any]) -> Dict[str, Any]:

    answer_raw = (state.get("answer_text") or state.get("llm_output") or "").strip()

    _log_trace({
        "ts": time.time(),
        "stage": "final",
        "query": state.get("query"),
        "answer_raw": answer_raw
    })

    lines = [l.strip() for l in answer_raw.splitlines() if l.strip()]

    answer = ""

    for line in lines:

        if line.lower().startswith(("context", "question", "answer")):
            continue

        answer = line
        break

    answer = _fix_page_format_in_sentence(answer)

    if not answer:
        answer = "No clear answer generated."

    return {
        "query": state.get("query"),
        "answer": answer,
        "source": state.get("source")
    }