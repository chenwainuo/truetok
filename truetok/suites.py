"""Official frontier benchmark loaders & graders (Zero-dep stdlib, SHA-256 cached):
- Area 1: Agentic Coding + Tools (Sandboxed Multi-File Workspace, Thinking ON)
- Area 2: EvalPlus HumanEval+ (Single-Shot Hard Coding, Thinking ON)
- Area 3: Berkeley Function Calling Leaderboard v3 (Simple + Multiple + Parallel)
- Area 4: NVIDIA RULER-style Long Context (Multi-Key NIAH + Variable Tracking @ 32K/128K + Warm Turn)
- Area 5: MATH-500 + GPQA Diamond (Hard Reasoning, Thinking ON)
- Area 6: Multi-Thread / Concurrent Serving (C=1, 4, 8)
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from truetok.client import OpenAIClient, percentile
from truetok.env.workspace_env import parse_fallback_tool_calls, run_agentic_task
from truetok.tracks.sandbox import extract_python_code
from truetok.tracks.track3_serving import run_track3_concurrency

CACHE_DIR = Path(os.environ.get("TRUETOK_CACHE_DIR", str(Path.home() / ".cache" / "truetok" / "datasets")))
AGENTIC_SWE_PATH = Path(__file__).resolve().parent.parent / "datasets" / "v2.0" / "agentic_swe.json"

# Lightweight stdlib numpy shim used ONLY if host Python lacks numpy when running EvalPlus tests.
_NUMPY_SHIM = """
import math as _m, sys as _sys, types as _types
try:
    import numpy as _real_np
except ImportError:
    _np = _types.ModuleType("numpy")
    def _isclose(a, b, rtol=1e-5, atol=1e-8):
        return abs(float(a) - float(b)) <= (atol + rtol * abs(float(b)))
    def _allclose(a, b, rtol=1e-5, atol=1e-8):
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(_allclose(x, y, rtol, atol) for x, y in zip(a, b))
        return _isclose(a, b, rtol, atol)
    _np.isclose = _isclose
    _np.allclose = _allclose
    _np.array = lambda x, *a, **kw: x
    _np.ndarray = list
    _np.bool_ = bool
    _np.floating = float
    _np.integer = int
    _np.isnan = _m.isnan
    _np.isinf = _m.isinf
    _sys.modules["numpy"] = _np
"""


def _http_get_cached(cache_name: str, url: str) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / cache_name
    if p.is_file() and p.stat().st_size > 0:
        return p.read_text(encoding="utf-8")
    req = urllib.request.Request(url, headers={"User-Agent": "truetok/0.2"})
    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                txt = r.read().decode("utf-8")
            p.write_text(txt, encoding="utf-8")
            return txt
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
    raise last_err if last_err else RuntimeError(f"Failed to fetch {url}")


def _fetch_hf_rows(dataset: str, config: str, split: str, total_rows: int, cache_prefix: str) -> List[Dict[str, Any]]:
    """Fetch paginated rows from public HuggingFace datasets-server (100 rows/page) with disk cache."""
    out: List[Dict[str, Any]] = []
    offset = 0
    while offset < total_rows:
        length = min(100, total_rows - offset)
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        raw = _http_get_cached(f"{cache_prefix}_{offset}_{length}.json", url)
        data = json.loads(raw)
        rows = data.get("rows") or []
        if not rows:
            break
        for r in rows:
            if isinstance(r, dict) and isinstance(r.get("row"), dict):
                out.append(r["row"])
        if len(rows) < length:
            break
        offset += len(rows)
    return out


def _stratified_sample(rows: List[Dict[str, Any]], k: int, seed: int = 20261214) -> List[Dict[str, Any]]:
    if k <= 0 or k >= len(rows):
        return list(rows)
    idxs = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    chosen = sorted(idxs[:k])
    return [rows[i] for i in chosen]


# ============================================================================
# Area 1: Agentic Multi-Turn Tool-Use Coding (Sandboxed Workspace, Thinking ON)
# ============================================================================
def run_suite_agentic(
    client: OpenAIClient,
    tier: str = "core",
    limit: int = 0,
    max_turns: int = 8,
    max_tokens_per_turn: int = 1536,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    tasks = json.loads(AGENTIC_SWE_PATH.read_text(encoding="utf-8"))
    if limit > 0:
        tasks = tasks[:limit]
    results: List[Dict[str, Any]] = []
    for t in tasks:
        results.append(run_agentic_task(
            client, t, max_turns=max_turns, max_tokens_per_turn=max_tokens_per_turn,
            temperature=temperature, top_p=top_p, seed=seed,
        ))
    solved = [r for r in results if r["solved"]]
    next_ttfts = [r["median_next_turn_ttft_ms"] for r in results if r["median_next_turn_ttft_ms"] is not None]
    decs = [r["median_decode_tps"] for r in results if r["median_decode_tps"] > 0]
    tot_tc = sum(r["tool_calls_total"] for r in results)
    tot_tc_err = sum(r["tool_schema_errors"] for r in results)
    tot_loops = sum(r["loops_detected"] for r in results)
    return {
        "status": "completed",
        "benchmark": "truetok_agentic_swe_v2",
        "tier": tier,
        "solved": len(solved),
        "total": len(results),
        "pass_pct": round(100.0 * len(solved) / max(1, len(results)), 2),
        "median_wall_s_per_solved": round(percentile([r["wall_s"] for r in solved], 50.0), 2) if solved else None,
        "total_wall_s": round(sum(r["wall_s"] for r in results), 2),
        "median_next_turn_ttft_ms": round(percentile(next_ttfts, 50.0), 2) if next_ttfts else None,
        "median_decode_tps": round(percentile(decs, 50.0), 2) if decs else 0.0,
        "tool_calls_total": tot_tc,
        "tool_schema_error_pct": round(100.0 * tot_tc_err / max(1, tot_tc), 2),
        "loop_count": tot_loops,
        "tasks": results,
    }


# ============================================================================
# Area 2: EvalPlus HumanEval+ (Official Single-Shot Coding, Thinking ON)
# ============================================================================
def _grade_humanevalplus(prompt: str, entry_point: str, test_code: str, completion: str) -> Tuple[bool, str]:
    code = extract_python_code(completion)
    if not code:
        return False, "empty_code"
    # If model wrote a standalone function def, use it directly; else append as function body to prompt
    if f"def {entry_point}" in code:
        full_src = f"{_NUMPY_SHIM}\nfrom typing import *\nimport math, re, collections, itertools, heapq, functools\n{code}\n\n{test_code}\ncheck({entry_point})\nprint('HEPLUS_PASS')\n"
    else:
        full_src = f"{_NUMPY_SHIM}\n{prompt}\n{code}\n\n{test_code}\ncheck({entry_point})\nprint('HEPLUS_PASS')\n"
    with tempfile.TemporaryDirectory(prefix="truetok_hep_") as td:
        p = Path(td) / "run_hep.py"
        p.write_text(full_src, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(p)], cwd=td, capture_output=True, text=True, timeout=8.0)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:
            return False, f"err:{e}"
    if proc.returncode == 0 and "HEPLUS_PASS" in proc.stdout:
        return True, "ok"
    lines = (proc.stderr or proc.stdout or "").strip().splitlines()
    return False, (lines[-1][:140] if lines else f"rc={proc.returncode}")


def run_suite_humanevalplus(
    client: OpenAIClient,
    tier: str = "core",
    limit: int = 0,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    rows_override: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    rows = rows_override if rows_override is not None else _fetch_hf_rows(
        "evalplus/humanevalplus", "default", "test", 164, "evalplus_humanevalplus"
    )
    k = limit if limit > 0 else (30 if tier == "core" else len(rows))
    chosen = _stratified_sample(rows, k, seed=20261214)
    results: List[Dict[str, Any]] = []
    passed = 0
    loops = 0
    empties = 0
    decs: List[float] = []
    ttfas: List[float] = []

    for idx, row in enumerate(chosen):
        prompt = (
            "Complete the following Python function cleanly and accurately. "
            "Output ONLY the complete Python code inside a ```python block.\n\n"
            f"```python\n{row['prompt']}\n```"
        )
        r = client.chat_stream(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + idx,
        )
        if r.loop_detected:
            loops += 1
        if r.empty_answer:
            empties += 1
        if r.decode_tps > 0:
            decs.append(r.decode_tps)
        if r.ttfa_ms is not None:
            ttfas.append(r.ttfa_ms)
        ok, detail = (False, r.error) if r.error else _grade_humanevalplus(
            row["prompt"], row["entry_point"], row["test"], r.content
        )
        if ok:
            passed += 1
        results.append({
            "task_id": row["task_id"],
            "pass": ok,
            "detail": detail,
            "completion_tokens": r.completion_tokens,
            "decode_tps": round(r.decode_tps, 2),
            "ttft_ms": round(r.ttft_ms, 2),
            "ttfa_ms": round(r.ttfa_ms, 2) if r.ttfa_ms is not None else None,
            "loop_detected": r.loop_detected,
            "empty_answer": r.empty_answer,
        })

    return {
        "status": "completed",
        "benchmark": "evalplus/humanevalplus",
        "tier": tier,
        "passed": passed,
        "total": len(results),
        "pass_pct": round(100.0 * passed / max(1, len(results)), 2),
        "median_decode_tps": round(percentile(decs, 50.0), 2) if decs else 0.0,
        "median_ttfa_ms": round(percentile(ttfas, 50.0), 2) if ttfas else None,
        "loop_count": loops,
        "empty_answer_count": empties,
        "tasks": results,
    }


# ============================================================================
# Area 3: Official BFCL v3 (Berkeley Function Calling Leaderboard: simple/multiple/parallel)
# ============================================================================
def _bfcl_norm_type(t: Any) -> str:
    m = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    s = str(t or "string").lower()
    return m.get(s, s)


def _bfcl_to_openai_tools(funcs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    for fn in funcs:
        raw_params = fn.get("parameters") or {"type": "object", "properties": {}}
        props: Dict[str, Any] = {}
        for pk, pv in (raw_params.get("properties") or {}).items():
            if not isinstance(pv, dict):
                continue
            p2 = dict(pv)
            p2["type"] = _bfcl_norm_type(p2.get("type", "string"))
            if p2["type"] == "array" and isinstance(p2.get("items"), dict):
                p2["items"] = dict(p2["items"])
                p2["items"]["type"] = _bfcl_norm_type(p2["items"].get("type", "string"))
            props[pk] = p2
        tools.append({
            "type": "function",
            "function": {
                "name": str(fn.get("name", "")).replace(".", "_"),
                "description": str(fn.get("description", "")),
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": list(raw_params.get("required") or []),
                },
            },
        })
    return tools


_BFCL_EXPR_RE = re.compile(r"^(?:lambda\s+[a-zA-Z_][a-zA-Z0-9_,\s]*:\s*)?[0-9a-zA-Z_+\-*/^().\s]+$")


def _norm_bfcl_expr(s: str) -> Optional[str]:
    low = s.strip().lower()
    if not low or not _BFCL_EXPR_RE.match(low):
        return None
    if not any(op in low for op in "+-*/^"):
        return None
    low = low.replace("**", "^")
    low = re.sub(r"\s*([+\-*/^():])\s*", r"\1", low)
    low = re.sub(r"\s+", " ", low)
    return low


def _val_matches(actual: Any, allowed: List[Any]) -> bool:
    for exp in allowed:
        if actual == exp:
            return True
        if isinstance(actual, (int, float)) and isinstance(exp, (int, float)) and not isinstance(actual, bool):
            if abs(float(actual) - float(exp)) < 1e-4:
                return True
        if isinstance(actual, str) and isinstance(exp, str):
            if actual.strip().lower() == exp.strip().lower():
                return True
            na, ne = _norm_bfcl_expr(actual), _norm_bfcl_expr(exp)
            if na is not None and na == ne:
                return True
    return False


def _grade_bfcl_calls(calls: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]) -> Tuple[bool, str]:
    parsed_calls: List[Tuple[str, Dict[str, Any]]] = []
    for tc in calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name", "")).strip()
        raw_a = fn.get("arguments", "{}")
        if isinstance(raw_a, str):
            try:
                args = json.loads(raw_a) if raw_a.strip() else {}
            except Exception:
                return False, "invalid_json_args"
        elif isinstance(raw_a, dict):
            args = raw_a
        else:
            return False, "bad_args_type"
        if not isinstance(args, dict):
            return False, "args_not_dict"
        parsed_calls.append((name, args))

    if len(parsed_calls) != len(ground_truth):
        return False, f"count_mismatch:{len(parsed_calls)}!={len(ground_truth)}"

    used = [False] * len(parsed_calls)
    for gt_entry in ground_truth:
        gt_name, gt_args = next(iter(gt_entry.items()))
        gt_norm = gt_name.replace(".", "_")
        matched_idx = -1
        for i, (cname, cargs) in enumerate(parsed_calls):
            if used[i]:
                continue
            if cname not in (gt_name, gt_norm):
                continue
            ok = True
            for arg_k, allowed_vals in gt_args.items():
                if arg_k not in cargs:
                    if "" not in allowed_vals and None not in allowed_vals:
                        ok = False
                        break
                else:
                    if not _val_matches(cargs[arg_k], allowed_vals):
                        ok = False
                        break
            if ok:
                matched_idx = i
                break
        if matched_idx < 0:
            return False, f"missing_or_wrong:{gt_name}"
        used[matched_idx] = True
    return True, "ok"


def run_suite_bfcl(
    client: OpenAIClient,
    tier: str = "core",
    limit: int = 0,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    items_override: Optional[List[Tuple[str, Dict[str, Any], List[Dict[str, Any]]]]] = None,
) -> Dict[str, Any]:
    items: List[Tuple[str, Dict[str, Any], List[Dict[str, Any]]]] = []
    if items_override is not None:
        items = items_override
    else:
        per_cat = (limit // 3 or 1) if limit > 0 else (20 if tier == "core" else 100)
        base = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
        for cat in ("simple", "multiple", "parallel"):
            q_lines = _http_get_cached(f"bfcl_v3_{cat}_q.jsonl", f"{base}/BFCL_v3_{cat}.json").splitlines()
            a_lines = _http_get_cached(f"bfcl_v3_{cat}_a.jsonl", f"{base}/possible_answer/BFCL_v3_{cat}.json").splitlines()
            ans_map = {}
            for line in a_lines:
                if line.strip():
                    o = json.loads(line)
                    ans_map[o["id"]] = o["ground_truth"]
            q_rows = [json.loads(l) for l in q_lines if l.strip()]
            for q in _stratified_sample(q_rows, per_cat, seed=20261214):
                if q["id"] in ans_map:
                    items.append((cat, q, ans_map[q["id"]]))

    passed = 0
    native_ok = 0
    by_cat: Dict[str, List[int]] = {}
    decs: List[float] = []
    ttfts: List[float] = []
    results: List[Dict[str, Any]] = []

    for idx, (cat, q, gt) in enumerate(items):
        msgs = q["question"][0] if isinstance(q["question"], list) and q["question"] else []
        tools = _bfcl_to_openai_tools(q.get("function") or [])
        r = client.chat_stream(
            msgs, max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed + idx,
            tools=tools, tool_choice="auto",
        )
        if r.decode_tps > 0:
            decs.append(r.decode_tps)
        ttfts.append(r.ttft_ms)
        calls = list(r.tool_calls)
        if calls:
            native_ok += 1
        else:
            calls = parse_fallback_tool_calls(r.content)
        ok, detail = (False, r.error) if r.error else _grade_bfcl_calls(calls, gt)
        if ok:
            passed += 1
        bc = by_cat.setdefault(cat, [0, 0])
        bc[1] += 1
        if ok:
            bc[0] += 1
        results.append({
            "id": q["id"],
            "category": cat,
            "pass": ok,
            "detail": detail,
            "native_tool_calls": r.native_tool_calls,
            "ttft_ms": round(r.ttft_ms, 2),
            "decode_tps": round(r.decode_tps, 2),
        })

    return {
        "status": "completed",
        "benchmark": "gorilla-llm/BFCL_v3",
        "tier": tier,
        "passed": passed,
        "total": len(results),
        "pass_pct": round(100.0 * passed / max(1, len(results)), 2),
        "native_tool_call_pct": round(100.0 * native_ok / max(1, len(results)), 2),
        "by_category": {
            c: {"passed": v[0], "total": v[1], "pass_pct": round(100.0 * v[0] / max(1, v[1]), 2)}
            for c, v in by_cat.items()
        },
        "median_ttft_ms": round(percentile(ttfts, 50.0), 2) if ttfts else 0.0,
        "median_decode_tps": round(percentile(decs, 50.0), 2) if decs else 0.0,
        "tasks": results,
    }


# ============================================================================
# Area 4: NVIDIA RULER-style Long Context (Multi-Key NIAH + Variable Tracking @ 32K/128K + Warm Turn)
# ============================================================================
def _build_ruler_task(kind: str, target_tokens: int, seed: int, nonce: str) -> Tuple[str, str]:
    """Deterministic RULER-style natural-language multi-key NIAH or 4-hop variable tracking."""
    rng = random.Random(seed)
    target_chars = max(1024, int(target_tokens * 2.90))
    filler_topics = (
        "telemetry pipeline", "storage controller", "network fabric", "scheduler queue",
        "shader compiler", "packet broker", "index compactor", "audit logger",
    )

    if kind == "vt":
        # 4-hop Variable Tracking scattered across 15%, 38%, 62%, 85% of the context
        val = str(rng.randint(10000, 99999))
        vars_chain = [f"VAR_{rng.choice('ABCDEFGH')}{i}" for i in range(4)]
        inserts = [
            (0.15, f"\n[STATE] Assign {vars_chain[0]} = {val}.\n"),
            (0.38, f"\n[STATE] Assign {vars_chain[1]} = {vars_chain[0]}.\n"),
            (0.62, f"\n[STATE] Assign {vars_chain[2]} = {vars_chain[1]}.\n"),
            (0.85, f"\n[STATE] Assign {vars_chain[3]} = {vars_chain[2]}.\n"),
        ]
        question = (
            f"\n\nQuestion: Following all [STATE] assignments in the log above, "
            f"what is the final integer value of {vars_chain[3]}? End with `FINAL: <number>`."
        )
        expected = val
    else:
        # Multi-Key NIAH: 4 distractor keys + 1 target key scattered across the context
        keys = [f"KEY-{rng.randint(1000, 9999)}-{c}" for c in ("ALPHA", "BETA", "GAMMA", "DELTA")]
        vals = [f"VAL-{rng.randint(100000, 999999)}" for _ in range(4)]
        pick = rng.randint(0, 3)
        inserts = [
            (0.18 + i * 0.21, f"\n[SECRET-ENTRY] The value recorded for {keys[i]} is {vals[i]}.\n")
            for i in range(4)
        ]
        question = (
            f"\n\nQuestion: What is the exact value recorded for {keys[pick]} in the log above? "
            f"Reply with ONLY the value (format VAL-XXXXXX)."
        )
        expected = vals[pick]

    header = f"[truetok-ruler:{nonce}]\nRead the operational archive carefully.\n\n"
    body_budget = max(512, target_chars - len(header) - len(question) - sum(len(s) for _, s in inserts))
    chunks: List[str] = []
    cur = 0
    ins_idx = 0
    step = 1
    while cur < body_budget:
        while ins_idx < len(inserts) and cur >= int(body_budget * inserts[ins_idx][0]):
            chunks.append(inserts[ins_idx][1])
            ins_idx += 1
        topic = filler_topics[(step * 5 + rng.randint(0, 7)) % len(filler_topics)]
        line = (
            f"Entry #{step:05d} ({topic}): cluster node-{rng.randint(1, 512):03d} completed "
            f"checkpoint epoch {rng.randint(100, 9999)} in {rng.randint(5, 450)}.{rng.randint(0, 9)} ms "
            f"with zero CRC errors.\n"
        )
        chunks.append(line)
        cur += len(line)
        step += 1
    while ins_idx < len(inserts):
        chunks.append(inserts[ins_idx][1])
        ins_idx += 1
    return header + "".join(chunks) + question, expected


def run_suite_ruler(
    client: OpenAIClient,
    contexts: List[int],
    tier: str = "core",
    max_tokens: int = 512,
    measure_warm_turn: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    run_id = uuid.uuid4().hex[:8]
    kinds = ("mk_niah", "vt") if tier == "core" else ("mk_niah", "mk_niah", "vt", "vt")
    results: List[Dict[str, Any]] = []
    unexpected_cached = 0
    passed = 0

    for ctx_len in contexts:
        for idx, kind in enumerate(kinds):
            nonce = f"{run_id}-{ctx_len}-{kind}-{idx}"
            prompt, expected = _build_ruler_task(kind, ctx_len, seed=seed + ctx_len + idx * 97, nonce=nonce)
            r_cold = client.chat_stream(
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0.0, top_p=1.0, seed=seed + idx,
            )
            if r_cold.cached_tokens > 0:
                unexpected_cached += r_cold.cached_tokens
            hit = (r_cold.error is None and expected in (r_cold.content + "\n" + r_cold.reasoning))
            if hit:
                passed += 1
            entry: Dict[str, Any] = {
                "context": ctx_len,
                "kind": kind,
                "pass": hit,
                "prompt_tokens": r_cold.prompt_tokens,
                "cached_tokens": r_cold.cached_tokens,
                "cold_ttft_ms": round(r_cold.ttft_ms, 2),
                "cold_prefill_tps": round(r_cold.prefill_tps, 2),
                "decode_tps": round(r_cold.decode_tps, 2),
                "error": r_cold.error,
            }
            if measure_warm_turn and idx == 0 and r_cold.error is None:
                r_warm = client.chat_stream(
                    [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": r_cold.content or expected},
                        {"role": "user", "content": "Repeat that exact answer one more time to confirm."},
                    ],
                    max_tokens=max(64, max_tokens), temperature=0.0, top_p=1.0, seed=seed + 999,
                )
                entry["warm_next_turn_ttft_ms"] = round(r_warm.ttft_ms, 2)
                entry["warm_cached_tokens"] = r_warm.cached_tokens
                entry["warm_pass"] = (r_warm.error is None and expected in (r_warm.content + "\n" + r_warm.reasoning))
            results.append(entry)

    warm_ttfts = [r["warm_next_turn_ttft_ms"] for r in results if "warm_next_turn_ttft_ms" in r]
    pfs = [r["cold_prefill_tps"] for r in results if r["cold_prefill_tps"] > 0]
    decs = [r["decode_tps"] for r in results if r["decode_tps"] > 0]
    return {
        "status": "completed",
        "benchmark": "nvidia_ruler_style",
        "tier": tier,
        "passed": passed,
        "total": len(results),
        "pass_pct": round(100.0 * passed / max(1, len(results)), 2),
        "median_cold_prefill_tps": round(percentile(pfs, 50.0), 2) if pfs else 0.0,
        "median_warm_next_turn_ttft_ms": round(percentile(warm_ttfts, 50.0), 2) if warm_ttfts else None,
        "median_decode_tps": round(percentile(decs, 50.0), 2) if decs else 0.0,
        "unexpected_cached_tokens": unexpected_cached,
        "tasks": results,
    }


# ============================================================================
# Area 5: Official MATH-500 + GPQA Diamond (Hard Reasoning, Thinking ON)
# ============================================================================
def _extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def _norm_math(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    for tok in ("\\,", "\\!", "\\;", "\\:", "\\ ", "\\quad", "\\qquad"):
        s = s.replace(tok, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac([0-9])([0-9])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\^\{\\circ\}", r"^\\circ", s)
    s = re.sub(r"_\{([0-9a-zA-Z])\}", r"_\1", s)
    s = re.sub(r"\^\{([0-9a-zA-Z])\}", r"^\1", s)
    # Strip thousands commas on standalone numbers (avoid stripping interval/tuple commas).
    if not any(ch in s for ch in "()[]"):
        s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\s+", "", s)
    # Canonicalize simple numeric inline fractions (a/b) to \frac{a}{b} and hoist minus signs.
    s = re.sub(r"(?<![a-zA-Z0-9])(\d+)/(\d+)(?![a-zA-Z0-9])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{-([^{}]+)\}\{([^{}]+)\}", r"-\\frac{\1}{\2}", s)
    return s


def _split_math_unit(s: str) -> Tuple[str, str]:
    """Split optional trailing unit (\\text{...}, \\mathrm{...}, \\mbox{...}, ^\\circ, \\%) from a normalized math string."""
    core = s
    if core.startswith("\\$"):
        core = core[2:]
    m = re.search(r"(?:\\(?:text|mathrm|mbox)\{([^{}]+)\}|(\^\\circ)|(\\%))$", core)
    if not m:
        return core, ""
    unit = (m.group(1) or m.group(2) or m.group(3) or "").strip().lower()
    return core[: m.start()], unit


def _to_fraction(s: str) -> Optional[Fraction]:
    """Parse exact rational from normalized math string (integer, decimal, \\frac{a}{b}, or mixed number a\\frac{b}{c})."""
    if not s:
        return None
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    # Mixed number: e.g. 137\frac{1}{2} or -3\frac{1}{4}
    mm = re.fullmatch(r"([+-]?\d+)\\frac\{(\d+)\}\{(\d+)\}", s)
    if mm:
        whole = int(mm.group(1))
        num, den = int(mm.group(2)), int(mm.group(3))
        if den == 0:
            return None
        sign = -1 if mm.group(1).startswith("-") else 1
        return Fraction(whole) + sign * Fraction(num, den)
    # Pure fraction: e.g. -\frac{3}{4} or \frac{16}{49}
    mf = re.fullmatch(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", s)
    if mf:
        den = int(mf.group(3))
        if den == 0:
            return None
        val = Fraction(int(mf.group(2)), den)
        return -val if mf.group(1) == "-" else val
    # Plain integer or decimal
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s):
        try:
            return Fraction(s)
        except ValueError:
            return None
    return None


def _grade_math500(text: str, expected: str) -> bool:
    cand = _extract_boxed(text)
    if cand is None:
        ms = re.findall(r"FINAL\s*:\s*([^\n]+)", text, re.IGNORECASE)
        cand = ms[-1].strip() if ms else text.strip().splitlines()[-1] if text.strip() else ""
    nc, ne = _norm_math(cand), _norm_math(expected)
    if nc == ne:
        return True
    fc, fe = _to_fraction(nc), _to_fraction(ne)
    if fc is not None and fe is not None:
        return fc == fe or abs(float(fc) - float(fe)) < 1e-6
    cc, uc = _split_math_unit(nc)
    ce, ue = _split_math_unit(ne)
    if (uc or ue) and (not uc or not ue or uc == ue):
        if cc == ce and cc:
            return True
        fcc, fee = _to_fraction(cc), _to_fraction(ce)
        if fcc is not None and fee is not None:
            return fcc == fee or abs(float(fcc) - float(fee)) < 1e-6
    try:
        return abs(float(nc) - float(ne)) < 1e-6
    except ValueError:
        return False


def _grade_mc_letter(text: str, expected_letter: str, max_letter: str) -> bool:
    exp = expected_letter.strip().upper()
    rng = f"A-{max_letter}"
    # 1. Explicit FINAL / FINAL ANSWER with separator (allow markdown bold/backticks/parens/boxed); last match wins.
    m_final = re.findall(
        rf"(?i:(?:\*{{0,2}}|`?)final(?:\s+answer)?(?:\*{{0,2}}|`?))\s*[:=\-]\s*(?:\*{{0,2}}|`?|\\boxed\{{|\()?([{rng}{rng.lower()}])(?:\}}|\)|\*{{0,2}}|`?)\b",
        text,
    )
    if m_final:
        return m_final[-1].upper() == exp
    # 2. Explicit ANSWER with punctuation separator (: = -); last match wins.
    m_ans = re.findall(
        rf"(?i:(?:\*{{0,2}}|`?)answer(?:\*{{0,2}}|`?))\s*[:=\-]\s*(?:\*{{0,2}}|`?|\\boxed\{{|\()?([{rng}{rng.lower()}])(?:\}}|\)|\*{{0,2}}|`?)\b",
        text,
    )
    if m_ans:
        return m_ans[-1].upper() == exp
    # 3. "answer is <UPPERCASE LETTER>" (uppercase avoids matching English article "answer is a ...").
    m_is = re.findall(
        rf"(?i:\banswer\s+is)\s+(?:\*{{0,2}}|`?|\\boxed\{{|\()?([{rng}])(?:\}}|\)|\*{{0,2}}|`?)\b",
        text,
    )
    if m_is:
        return m_is[-1].upper() == exp
    # 4. Fallback: last standalone uppercase option letter near the end of the response.
    ms = re.findall(rf"\b([{rng}])\b", text.strip()[-48:])
    return bool(ms and ms[-1].upper() == exp)


def _grade_gpqa(text: str, expected_letter: str) -> bool:
    return _grade_mc_letter(text, expected_letter, "D")


def run_suite_reasoning(
    client: OpenAIClient,
    tier: str = "core",
    math_limit: int = 0,
    gpqa_limit: int = 0,
    max_tokens: int = 2560,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    math_override: Optional[List[Dict[str, Any]]] = None,
    gpqa_override: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    math_rows = math_override if math_override is not None else _fetch_hf_rows(
        "HuggingFaceH4/MATH-500", "default", "test", 500, "hf_math500"
    )
    gpqa_rows = gpqa_override if gpqa_override is not None else _fetch_hf_rows(
        "fingertap/GPQA-Diamond", "default", "test", 198, "hf_gpqa_diamond"
    )
    mk = math_limit if math_limit > 0 else (25 if tier == "core" else len(math_rows))
    gk = gpqa_limit if gpqa_limit > 0 else (15 if tier == "core" else len(gpqa_rows))
    m_chosen = _stratified_sample(math_rows, mk, seed=20261214)
    g_chosen = _stratified_sample(gpqa_rows, gk, seed=20261214)

    m_pass = g_pass = loops = empties = 0
    decs: List[float] = []
    solved_toks: List[float] = []
    tasks: List[Dict[str, Any]] = []

    for idx, row in enumerate(m_chosen):
        prompt = (
            f"{row['problem']}\n\n"
            "Solve step by step and put your final simplified answer inside `\\boxed{...}`."
        )
        r = client.chat_stream([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed + idx)
        ok = (r.error is None) and _grade_math500(r.content, str(row["answer"]))
        if ok:
            m_pass += 1
            solved_toks.append(float(r.completion_tokens))
        if r.loop_detected:
            loops += 1
        if r.empty_answer:
            empties += 1
        if r.decode_tps > 0:
            decs.append(r.decode_tps)
        tasks.append({"suite": "math500", "id": row.get("unique_id", f"m{idx}"), "pass": ok, "tokens": r.completion_tokens, "decode_tps": round(r.decode_tps, 2), "loop": r.loop_detected, "empty": r.empty_answer})

    for idx, row in enumerate(g_chosen):
        prompt = (
            f"{row['question']}\n\n"
            "Think carefully and end your response with `FINAL: <A|B|C|D>`."
        )
        r = client.chat_stream([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed + 1000 + idx)
        ok = (r.error is None) and _grade_gpqa(r.content, str(row["answer"]))
        if ok:
            g_pass += 1
            solved_toks.append(float(r.completion_tokens))
        if r.loop_detected:
            loops += 1
        if r.empty_answer:
            empties += 1
        if r.decode_tps > 0:
            decs.append(r.decode_tps)
        tasks.append({"suite": "gpqa_diamond", "id": f"gpqa_{idx}", "pass": ok, "tokens": r.completion_tokens, "decode_tps": round(r.decode_tps, 2), "loop": r.loop_detected, "empty": r.empty_answer})

    tot_p = m_pass + g_pass
    tot_n = len(m_chosen) + len(g_chosen)
    return {
        "status": "completed",
        "benchmark": "MATH-500+GPQA-Diamond",
        "tier": tier,
        "passed": tot_p,
        "total": tot_n,
        "pass_pct": round(100.0 * tot_p / max(1, tot_n), 2),
        "math500_pass_pct": round(100.0 * m_pass / max(1, len(m_chosen)), 2),
        "gpqa_diamond_pass_pct": round(100.0 * g_pass / max(1, len(g_chosen)), 2),
        "median_tokens_per_solved": round(percentile(solved_toks, 50.0), 1) if solved_toks else None,
        "median_decode_tps": round(percentile(decs, 50.0), 2) if decs else 0.0,
        "loop_count": loops,
        "empty_answer_count": empties,
        "tasks": tasks,
    }


# ============================================================================
# Area 6: Everyday Instruction Following & General Knowledge (IFEval + MMLU-Pro Non-STEM)
# ============================================================================
_MMLU_PRO_NON_STEM_CATS = (
    "business", "law", "economics", "health", "history", "psychology", "philosophy",
)


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:['’-]\w+)*\b", text))


def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip() and re.search(r"[A-Za-z0-9]", s)]
    return len(parts)


def _cmp_relation(val: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "at least":
        return val >= target
    if rel == "less than":
        return val < target
    if rel in ("at most", "no more than"):
        return val <= target
    return val == target


def verify_ifeval_instruction(text: str, instr_id: str, kw: Dict[str, Any]) -> bool:
    """Pure-stdlib implementation of Google IFEval deterministic verifiers (24/25 rules)."""
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    s = (text or "").strip()
    if not s:
        return False

    if instr_id == "punctuation:no_comma":
        return "," not in s
    if instr_id == "length_constraints:number_words":
        return _cmp_relation(_count_words(s), int(kw.get("num_words", 0)), str(kw.get("relation", "at least")))
    if instr_id == "length_constraints:number_sentences":
        return _cmp_relation(_count_sentences(s), int(kw.get("num_sentences", 0)), str(kw.get("relation", "at least")))
    if instr_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", s) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 0))
    if instr_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
        n_total = int(kw.get("num_paragraphs", 0))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word", "")).strip().lower()
        if len(paras) != n_total or nth < 1 or nth > len(paras):
            return False
        m = re.match(r"[\W_]*([A-Za-z0-9']+)", paras[nth - 1])
        return bool(m and m.group(1).lower() == first_w)
    if instr_id == "keywords:existence":
        low = s.lower()
        return all(str(w).lower() in low for w in (kw.get("keywords") or []))
    if instr_id == "keywords:forbidden_words":
        low = s.lower()
        return all(re.search(r"\b" + re.escape(str(w).lower()) + r"\b", low) is None for w in (kw.get("forbidden_words") or []))
    if instr_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(r"\b" + re.escape(word) + r"\b", s.lower())) if word else 0
        return _cmp_relation(cnt, int(kw.get("frequency", 0)), str(kw.get("relation", "at least")))
    if instr_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        cnt = s.lower().count(letter) if letter else 0
        return _cmp_relation(cnt, int(kw.get("let_frequency", 0)), str(kw.get("let_relation", "at least")))
    if instr_id == "detectable_format:number_highlighted_sections":
        hits = re.findall(r"\*[^*\n]+\*", s)
        return len(hits) >= int(kw.get("num_highlights", 0))
    if instr_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", s))
    if instr_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", s)
        return len(bullets) == int(kw.get("num_bullets", 0))
    if instr_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "SECTION")).strip()
        cnt = len(re.findall(r"(?im)\b" + re.escape(spl) + r"\s+\d+", s))
        return cnt >= int(kw.get("num_sections", 0))
    if instr_id == "detectable_format:json_format":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False
    if instr_id == "detectable_format:constrained_response":
        return any(opt in s for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if instr_id == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", s)
        return len(phs) >= int(kw.get("num_placeholders", 0))
    if instr_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(pat, s, re.IGNORECASE))
    if instr_id == "change_case:english_lowercase":
        return s == s.lower()
    if instr_id == "change_case:english_capital":
        return s == s.upper()
    if instr_id == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", s) if w.isupper()]
        return _cmp_relation(len(caps), int(kw.get("capital_frequency", 0)), str(kw.get("capital_relation", "at least")))
    if instr_id == "startend:quotation":
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if instr_id == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip().strip('"').lower()
        return s.strip().strip('"').lower().endswith(ep) if ep else False
    if instr_id == "combination:two_responses":
        parts = [p.strip() for p in s.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if instr_id == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return bool(pr and s.lower().startswith(pr))
    return False


def verify_ifeval_item(text: str, instr_ids: List[str], kws: List[Dict[str, Any]]) -> List[bool]:
    """Verify all IFEval constraints for one item.

    When combination:repeat_prompt is requested and the response begins with the repeated prompt,
    evaluate the remaining constraints against the answer body after the repeated prompt prefix
    so forbidden_words or keyword/format checks are not confounded by the echoed prompt itself.
    """
    s = (text or "").strip()
    body = s
    for iid, kw in zip(instr_ids, kws):
        if iid == "combination:repeat_prompt":
            pr = str((kw or {}).get("prompt_to_repeat") or "").strip()
            if pr and s.lower().startswith(pr.lower()):
                body = s[len(pr):].strip()
            break
    checks: List[bool] = []
    for iid, kw in zip(instr_ids, kws):
        target = s if iid == "combination:repeat_prompt" else body
        checks.append(verify_ifeval_instruction(target, iid, kw))
    return checks


def _grade_mmlu_pro(text: str, expected_letter: str) -> bool:
    return _grade_mc_letter(text, expected_letter, "J")


def _fetch_mmlu_pro_non_stem(per_cat: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    fetch_len = min(100, max(per_cat * 3, 24))
    for cat in _MMLU_PRO_NON_STEM_CATS:
        qs = urllib.parse.urlencode({
            "dataset": "TIGER-Lab/MMLU-Pro",
            "config": "default",
            "split": "test",
            "where": f'"category"=\'{cat}\'',
            "offset": 0,
            "length": fetch_len,
        })
        url = f"https://datasets-server.huggingface.co/filter?{qs}"
        raw = _http_get_cached(f"hf_mmlu_pro_{cat}_len{fetch_len}.json", url)
        cat_rows = [r["row"] for r in json.loads(raw).get("rows", [])]
        if len(cat_rows) < per_cat:
            raise RuntimeError(
                f"MMLU-Pro category '{cat}' returned only {len(cat_rows)} rows (need {per_cat}; length={fetch_len})."
            )
        rows.extend(_stratified_sample(cat_rows, per_cat, seed=20261214))
    return rows


def run_suite_everyday(
    client: OpenAIClient,
    tier: str = "core",
    ifeval_limit: int = 0,
    mmlu_limit: int = 0,
    max_tokens: int = 1536,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    ifeval_override: Optional[List[Dict[str, Any]]] = None,
    mmlu_override: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Everyday Instruction Following (google/IFEval) + Non-STEM Knowledge (TIGER-Lab/MMLU-Pro)."""
    if ifeval_override is not None:
        if_rows = ifeval_override
    else:
        raw = _http_get_cached(
            "hf_google_ifeval.jsonl",
            "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl",
        )
        all_if = [json.loads(l) for l in raw.splitlines() if l.strip()]
        # Exclude language:response_language (requires external langdetect) so 100% of checks are pure stdlib exact
        if_rows = [r for r in all_if if "language:response_language" not in (r.get("instruction_id_list") or [])]

    ik = ifeval_limit if ifeval_limit > 0 else (25 if tier == "core" else len(if_rows))
    if_chosen = _stratified_sample(if_rows, ik, seed=20261214)

    if mmlu_override is not None:
        mp_chosen = mmlu_override[: (mmlu_limit if mmlu_limit > 0 else len(mmlu_override))]
    else:
        per_cat = max(1, (mmlu_limit // len(_MMLU_PRO_NON_STEM_CATS))) if mmlu_limit > 0 else (4 if tier == "core" else 30)
        mp_chosen = _fetch_mmlu_pro_non_stem(per_cat)
        if mmlu_limit > 0:
            mp_chosen = mp_chosen[:mmlu_limit]

    if_pass = mp_pass = loops = empties = 0
    decs: List[float] = []
    tasks: List[Dict[str, Any]] = []

    for idx, row in enumerate(if_chosen):
        r = client.chat_stream(
            [{"role": "user", "content": row["prompt"]}],
            max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed + idx,
        )
        ids = row.get("instruction_id_list") or []
        kws = row.get("kwargs") or [{} for _ in ids]
        checks = verify_ifeval_item(r.content, ids, kws)
        ok = (r.error is None) and bool(checks) and all(checks)
        if ok:
            if_pass += 1
        if r.loop_detected:
            loops += 1
        if r.empty_answer:
            empties += 1
        if r.decode_tps > 0:
            decs.append(r.decode_tps)
        tasks.append({
            "suite": "ifeval",
            "id": f"ifeval_{row.get('key', idx)}",
            "pass": ok,
            "constraints_passed": sum(1 for c in checks if c),
            "constraints_total": len(checks),
            "decode_tps": round(r.decode_tps, 2),
            "loop": r.loop_detected,
            "empty": r.empty_answer,
        })

    letters = "ABCDEFGHIJ"
    for idx, row in enumerate(mp_chosen):
        opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(row["options"][:10]))
        prompt = (
            f"Category: {row.get('category', 'general')}\n"
            f"Question: {row['question']}\n\nOptions:\n{opts}\n\n"
            "Think carefully and end your response with `FINAL: <letter>`."
        )
        r = client.chat_stream(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed + 2000 + idx,
        )
        ok = (r.error is None) and _grade_mmlu_pro(r.content, str(row["answer"]))
        if ok:
            mp_pass += 1
        if r.loop_detected:
            loops += 1
        if r.empty_answer:
            empties += 1
        if r.decode_tps > 0:
            decs.append(r.decode_tps)
        tasks.append({
            "suite": "mmlu_pro",
            "category": row.get("category", "general"),
            "id": f"mmlupro_{row.get('question_id', idx)}",
            "pass": ok,
            "decode_tps": round(r.decode_tps, 2),
            "loop": r.loop_detected,
            "empty": r.empty_answer,
        })

    tot_p = if_pass + mp_pass
    tot_n = len(if_chosen) + len(mp_chosen)
    return {
        "status": "completed",
        "benchmark": "google/IFEval+TIGER-Lab/MMLU-Pro(Non-STEM)",
        "tier": tier,
        "passed": tot_p,
        "total": tot_n,
        "pass_pct": round(100.0 * tot_p / max(1, tot_n), 2),
        "ifeval_pass_pct": round(100.0 * if_pass / max(1, len(if_chosen)), 2),
        "mmlu_pro_pass_pct": round(100.0 * mp_pass / max(1, len(mp_chosen)), 2),
        "median_decode_tps": round(percentile(decs, 50.0), 2) if decs else 0.0,
        "loop_count": loops,
        "empty_answer_count": empties,
        "tasks": tasks,
    }


# ============================================================================
# Area 7: Multi-Thread / Concurrent Serving Score (C=1, 4, 8)
# ============================================================================
def run_suite_multithread(
    client: OpenAIClient,
    concurrencies: List[int],
    max_tokens: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    res = run_track3_concurrency(client, concurrencies=concurrencies, max_tokens=max_tokens, seed=seed)
    levels = res.get("levels") or []
    by_c = {int(lv["concurrency"]): lv for lv in levels}
    c1 = by_c.get(1, {}).get("aggregate_output_tps", 0.0) or 0.0
    c4 = by_c.get(4, {}).get("aggregate_output_tps", 0.0) or 0.0
    c8 = by_c.get(8, {}).get("aggregate_output_tps", 0.0) or 0.0
    res["c1_agg_tps"] = c1
    res["c4_agg_tps"] = c4
    res["c8_agg_tps"] = c8
    res["c4_scaling_x"] = round(c4 / c1, 2) if (c1 > 0 and c4 > 0) else None
    res["c8_scaling_x"] = round(c8 / c1, 2) if (c1 > 0 and c8 > 0) else None
    return res
