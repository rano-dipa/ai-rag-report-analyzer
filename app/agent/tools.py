import os
import json
import re
from typing import List, Dict, Optional

from app.retriever import hybrid_search  # your retriever
from app.tools.python_executor import execute_python  # your sandboxed executor

TABLE_INDEX_PATH = "vector_db/table_index.json"

# -----------------------
# Retrieval helper
# -----------------------
def _safe_truncate(text: str, max_chars: int = 800) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    if last_space == -1:
        return cut
    return cut[:last_space] + "..."

def retrieval_tool(query: str, k: int = 5) -> str:
    docs = hybrid_search(query)[: max(k, 5)]
    context_blocks = []
    seen = set()
    for d in docs:
        text = d.get("text", "")
        meta = d.get("metadata", d.get("metadatas", {}))
        page = meta.get("page") if isinstance(meta, dict) else None
        safe_text = _safe_truncate(text, max_chars=800).replace("\n", " ").strip()
        key = (page, safe_text[:80])
        if key in seen:
            continue
        seen.add(key)
        page_label = f"Page {page}" if page is not None else "Page unknown"
        context_blocks.append(f"{page_label}: {safe_text}")
        if len(context_blocks) >= k:
            break
    return "\n\n".join(context_blocks)

# -----------------------
# Python execution tool
# -----------------------
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.S | re.I)
_INLINE_PY_RE = re.compile(r"^#\s*python\s*\n(.*)", re.S | re.I)

def _extract_python_code(text: str) -> Optional[str]:
    m = _CODE_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    m2 = _INLINE_PY_RE.search(text)
    if m2:
        return m2.group(1).strip()
    if "result =" in text and ("def " in text or "import " in text or "=" in text):
        return text.strip()
    return None

def python_tool(llm_output_or_code: str):
    code = _extract_python_code(llm_output_or_code)
    if not code:
        trimmed = llm_output_or_code.strip()
        if re.match(r"^[0-9\.\s\+\-\*\/\(\)eE,]+$", trimmed) and len(trimmed) < 200:
            code = f"result = {trimmed}"
        else:
            return {"success": False, "error": "No python code found in LLM output.", "result": None}
    try:
        exec_result = execute_python(code)  # your sandboxed executor
        # normalize return shape
        if isinstance(exec_result, dict) and "result" in exec_result:
            return {"success": True, "error": None, "result": exec_result["result"]}
        return {"success": True, "error": None, "result": exec_result}
    except Exception as e:
        return {"success": False, "error": str(e), "result": None}

# -----------------------
# Table tools
# -----------------------
def _load_table_index() -> List[Dict]:
    if not os.path.exists(TABLE_INDEX_PATH):
        return []
    with open(TABLE_INDEX_PATH, "r", encoding="utf8") as f:
        try:
            return json.load(f)
        except Exception:
            return []

def table_query(region_keyword: Optional[str] = None) -> List[Dict]:
    rows = _load_table_index()
    if not region_keyword:
        return rows
    rk = region_keyword.strip().lower()
    return [r for r in rows if r.get("region") and rk in r["region"].lower()]

def compare_pure_play(region_keyword: Optional[str] = None) -> Optional[str]:
    rows = _load_table_index()
    if not rows:
        return None
    region_row = None
    if region_keyword:
        for r in rows:
            if r.get("region") and region_keyword.strip().lower() in r["region"].lower():
                region_row = r
                break
    if not region_row and region_keyword:
        for r in rows:
            if r.get("region") and region_keyword.split()[0].lower() in r["region"].lower():
                region_row = r
                break
    national_row = None
    for r in rows:
        reg = str(r.get("region") or "").lower()
        if "national" in reg or "ireland" in reg or reg.strip() == "":
            national_row = r
            break
    if not region_row:
        return None
    reg_val = region_row.get("pure_play")
    nat_val = (national_row.get("pure_play") if national_row else None)
    page = region_row.get("page", "unknown")
    try:
        if reg_val is not None and nat_val is not None:
            diff = reg_val - nat_val
            pct = (diff / nat_val) * 100 if nat_val != 0 else None
            pct_str = f" ({pct:.1f}% difference)" if pct is not None else ""
            return f"Pure-Play concentration in {region_row.get('region')} is {reg_val} vs national {nat_val}{pct_str}. (Page {page})"
        elif reg_val is not None:
            return f"Pure-Play concentration in {region_row.get('region')} is {reg_val}. (Page {page})"
        else:
            return None
    except Exception:
        return None

# -----------------------
# Math intent detector
# -----------------------
_MATH_KEYWORDS = [
    "cagr", "compound annual growth rate", "compound growth", "calculate", "required growth rate",
    "per year", "annual growth", "2030", "target", "baseline", "to hit"
]

def detect_math_intent(query: str) -> bool:
    q = query.lower()
    if any(k in q for k in _MATH_KEYWORDS):
        return True
    if re.search(r"\bcalculate\b", q) and re.search(r"\d", q):
        return True
    return False