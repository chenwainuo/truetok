"""Unit & end-to-end tests for truetok v0.2.0 official frontier suites + sandboxed tool workspace."""
from __future__ import annotations

import json
import re
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from truetok.client import OpenAIClient
from truetok.env.workspace_env import WorkspaceEnv, parse_fallback_tool_calls
from truetok.suites import (
    AGENTIC_SWE_PATH,
    _grade_bfcl_calls,
    _grade_gpqa,
    _grade_humanevalplus,
    _grade_math500,
    _grade_mmlu_pro,
    run_suite_agentic,
    run_suite_bfcl,
    run_suite_humanevalplus,
    run_suite_multithread,
    run_suite_reasoning,
    run_suite_ruler,
    verify_ifeval_item,
)


def _start_agent_mock_server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            msgs = body.get("messages") or []
            tools = body.get("tools") or []
            all_txt = "\n".join(str(m.get("content", "")) for m in msgs)
            last_msg = msgs[-1] if msgs else {}

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(obj):
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            # Case 1: Agentic SWE task (swe_03_dag_scheduler)
            if "pkg/dag.py" in all_txt and tools:
                if last_msg.get("role") == "user":
                    emit({"choices": [{"delta": {"reasoning_content": "Let me inspect pkg/dag.py first."}}]})
                    emit({"choices": [{"delta": {"tool_calls": [{
                        "index": 0, "id": "call_1", "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "pkg/dag.py"})},
                    }]}}]})
                elif "def schedule_levels" in str(last_msg.get("content", "")):
                    fixed = (
                        "def schedule_levels(tasks):\n"
                        "    for deps in tasks.values():\n"
                        "        for d in deps:\n"
                        "            if d not in tasks: raise KeyError(d)\n"
                        "    rem = {k: set(v) for k, v in tasks.items()}\n"
                        "    waves = []\n"
                        "    while rem:\n"
                        "        ready = sorted(k for k, v in rem.items() if not v)\n"
                        "        if not ready: raise ValueError('cycle')\n"
                        "        waves.append(ready)\n"
                        "        for k in ready: del rem[k]\n"
                        "        for v in rem.values(): v.difference_update(ready)\n"
                        "    return waves\n"
                    )
                    emit({"choices": [{"delta": {"tool_calls": [{
                        "index": 0, "id": "call_2", "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": "pkg/dag.py", "content": fixed})},
                    }]}}]})
                elif "OK: wrote pkg/dag.py" in str(last_msg.get("content", "")):
                    emit({"choices": [{"delta": {"tool_calls": [{
                        "index": 0, "id": "call_3", "type": "function",
                        "function": {"name": "run_tests", "arguments": "{}"},
                    }]}}]})
                else:
                    emit({"choices": [{"delta": {"content": "Fixed schedule_levels and verified all tests pass."}}]})
                emit({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 120, "completion_tokens": 30}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # Case 2: BFCL tool call
            if tools and "calculate_triangle_area" in json.dumps(tools):
                emit({"choices": [{"delta": {"tool_calls": [{
                    "index": 0, "id": "bf_1", "type": "function",
                    "function": {"name": "calculate_triangle_area", "arguments": json.dumps({"base": 10, "height": 5})},
                }]}}]})
                emit({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 60, "completion_tokens": 12}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # Case 3: HumanEval+, RULER, MATH-500, GPQA, concurrency
            last_txt = str(last_msg.get("content", ""))
            if "def add_two" in last_txt:
                ans = "```python\ndef add_two(a, b):\n    return a + b\n```"
            elif "[SECRET-ENTRY]" in all_txt:
                m_key = re.search(r"recorded for (KEY-\d+-[A-Z]+)", all_txt)
                val = "VAL-000000"
                if m_key:
                    m_val = re.search(rf"for {re.escape(m_key.group(1))} is (VAL-\d+)", all_txt)
                    if m_val:
                        val = m_val.group(1)
                ans = val
            elif "[STATE] Assign" in all_txt:
                m_v = re.search(r"Assign VAR_[A-H]0 = (\d+)", all_txt)
                ans = f"FINAL: {m_v.group(1) if m_v else '0'}"
            elif "boxed" in last_txt:
                ans = "Therefore the answer is \\boxed{42}."
            elif "FINAL: <A|B|C|D>" in last_txt:
                ans = "FINAL: C"
            else:
                ans = "ok response"

            time.sleep(0.004)
            emit({"choices": [{"delta": {"content": ans}}]})
            emit({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 16}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class TestSuitesV2(unittest.TestCase):
    def test_all_10_agentic_tasks_fail_before_fix_and_guard_paths(self):
        tasks = json.loads(AGENTIC_SWE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(tasks), 10)
        for t in tasks:
            env = WorkspaceEnv(t["files"])
            try:
                passed, _ = env.verify_hidden_tests(t["hidden_tests"])
                self.assertFalse(passed, f"Task {t['id']} should fail hidden tests before agent fix!")
                out, _ = env.execute_tool("read_file", {"path": "../etc/passwd"})
                self.assertIn("Unsafe path", out)
            finally:
                env.close()

    def test_fallback_tool_call_parsers_and_graders(self):
        xml = '<tool_call><function=patch_file><parameter=path>pkg/a.py</parameter><parameter=old_text>x</parameter><parameter=new_text>y</parameter></function></tool_call>'
        parsed = parse_fallback_tool_calls(xml)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["function"]["name"], "patch_file")
        self.assertEqual(json.loads(parsed[0]["function"]["arguments"])["path"], "pkg/a.py")

        self.assertTrue(_grade_math500(r"Steps... $\boxed{\frac{1}{2}}$", r"\dfrac{1}{2}"))
        self.assertTrue(_grade_gpqa("Reasoning...\nFINAL: B", "B"))
        self.assertFalse(_grade_gpqa("FINAL: A", "B"))

        ok_bf, _ = _grade_bfcl_calls(
            [{"function": {"name": "spotify_play", "arguments": '{"artist":"Taylor Swift","duration":20}'}}],
            [{"spotify.play": {"artist": ["Taylor Swift"], "duration": [20]}}],
        )
        self.assertTrue(ok_bf)

        ok_hep, _ = _grade_humanevalplus(
            "def f(x: float) -> float:\n", "f",
            "import numpy as np\ndef check(c):\n    assert np.allclose([c(1.0)], [2.0])\n",
            "```python\ndef f(x):\n    return x + 1.0\n```",
        )
        self.assertTrue(ok_hep)

    def test_grader_regression_cases(self):
        # 1. MATH-500 formatting & exact rational equivalence
        self.assertTrue(_grade_math500(r"$\boxed{10080}$", r"10,\!080"))
        self.assertTrue(_grade_math500(r"$\boxed{10,080}$", "10080"))
        self.assertFalse(_grade_math500(r"$\boxed{(1200)}$", "(1, 200)"))
        self.assertTrue(_grade_math500(r"$\boxed{5.4}$", r"5.4 \text{ cents}"))
        self.assertTrue(_grade_math500(r"$\boxed{5.4\ \text{cents}}$", r"5.4 \text{ cents}"))
        self.assertFalse(_grade_math500(r"$\boxed{5.4 \text{ dollars}}$", r"5.4 \text{ cents}"))
        self.assertTrue(_grade_math500(r"$\boxed{(3/5, 8/3]}$", r"\left(\frac{3}{5},\frac{8}{3}\right]"))
        self.assertTrue(
            _grade_math500(
                r"$\boxed{\begin{pmatrix} \frac{16}{49} \\ \frac{48}{49} \\ \frac{24}{49} \end{pmatrix}}$",
                r"\begin{pmatrix} 16/49 \\ 48/49 \\ 24/49 \end{pmatrix}",
            )
        )
        self.assertTrue(_grade_math500(r"$\boxed{\frac{275}{2}}$", r"137 \frac{1}{2}"))
        self.assertTrue(_grade_math500(r"$\boxed{137.5}$", r"137 \frac{1}{2}"))
        self.assertTrue(_grade_math500(r"$\boxed{10123_8}$", r"10123_{8}"))
        self.assertFalse(_grade_math500(r"$\boxed{137.4}$", r"137 \frac{1}{2}"))

        # 2. GPQA / MMLU-Pro: prose false positives, markdown formatting, last-match wins
        self.assertTrue(_grade_gpqa("To answer a question like this, check A first.\nFINAL: **C**", "C"))
        self.assertTrue(_grade_gpqa("The answer is a complex molecule.\n**FINAL:** `D`", "D"))
        self.assertTrue(_grade_gpqa("Answer: A? No, let us recalculate.\nFINAL: \\boxed{B}", "B"))
        self.assertFalse(_grade_gpqa("To answer a question, check carefully.\nFINAL: **C**", "A"))
        self.assertTrue(_grade_mmlu_pro("In order to answer a legal query properly...\nFINAL: **H**", "H"))
        self.assertTrue(_grade_mmlu_pro("First thought Answer: B, revised FINAL ANSWER: G", "G"))

        # 3. IFEval: combination:repeat_prompt + forbidden_words (e.g. key 374 & 3371)
        prompt_374 = (
            'Rewrite the following sentence in a more formal way: "Them youngins be always on that damn phone". '
            'Imagine you are the president of the United States. Avoid using the word "youngins" and "damn" '
            "throughout your entire response."
        )
        ids_374 = ["combination:repeat_prompt", "keywords:forbidden_words"]
        kws_374 = [{"prompt_to_repeat": prompt_374}, {"forbidden_words": ["youngins", "damn"]}]
        good_resp = prompt_374 + "\n\nMy fellow Americans, the youth are perpetually engaged with their mobile devices."
        bad_resp = prompt_374 + "\n\nMy fellow Americans, those youngins are always on that phone."
        self.assertEqual(verify_ifeval_item(good_resp, ids_374, kws_374), [True, True])
        self.assertEqual(verify_ifeval_item(bad_resp, ids_374, kws_374), [True, False])

        # 4. BFCL v3: math expression caret vs ** and operator spacing (parallel_72)
        ok_expr, _ = _grade_bfcl_calls(
            [{"function": {"name": "integrate", "arguments": '{"function":"2x^2+3x-1","start_x":-1,"end_x":3,"method":"simpson"}'}}],
            [{"integrate": {"function": ["2x**2 + 3x - 1", "lambda x: 2x**2 + 3x - 1"], "start_x": [-1], "end_x": [3], "method": ["simpson"]}}],
        )
        self.assertTrue(ok_expr)
        bad_expr, _ = _grade_bfcl_calls(
            [{"function": {"name": "integrate", "arguments": '{"function":"2x^3+3x-1","start_x":-1,"end_x":3,"method":"simpson"}'}}],
            [{"integrate": {"function": ["2x**2 + 3x - 1"], "start_x": [-1], "end_x": [3], "method": ["simpson"]}}],
        )
        self.assertFalse(bad_expr)

    def test_v2_suites_end_to_end_against_mock_server(self):
        srv = _start_agent_mock_server()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            cli = OpenAIClient(url, "mock-model")

            # Area 1: Agentic SWE (run task #3 dag_scheduler via multi-turn tool loop!)
            all_swe = json.loads(AGENTIC_SWE_PATH.read_text(encoding="utf-8"))
            dag_task = [t for t in all_swe if t["id"] == "swe_03_dag_scheduler"][0]
            from truetok.env.workspace_env import run_agentic_task
            ag_res = run_agentic_task(cli, dag_task, max_turns=6)
            self.assertTrue(ag_res["solved"], ag_res)
            self.assertEqual(ag_res["turns_used"], 4)
            self.assertEqual(ag_res["tool_calls_total"], 3)
            self.assertEqual(ag_res["tool_schema_errors"], 0)
            self.assertIsNotNone(ag_res["median_next_turn_ttft_ms"])

            # Area 2: HumanEval+
            he = run_suite_humanevalplus(cli, rows_override=[{
                "task_id": "HumanEval/mock", "prompt": "def add_two(a: int, b: int) -> int:\n",
                "entry_point": "add_two", "test": "def check(c):\n    assert c(2, 3) == 5\n",
            }])
            self.assertEqual(he["pass_pct"], 100.0)

            # Area 3: BFCL v3
            bf = run_suite_bfcl(cli, items_override=[(
                "simple",
                {
                    "id": "simple_0",
                    "question": [[{"role": "user", "content": "Triangle area base 10 height 5"}]],
                    "function": [{"name": "calculate_triangle_area", "description": "area", "parameters": {"type": "dict", "properties": {"base": {"type": "integer"}, "height": {"type": "integer"}}, "required": ["base", "height"]}}],
                },
                [{"calculate_triangle_area": {"base": [10], "height": [5]}}],
            )])
            self.assertEqual(bf["pass_pct"], 100.0)
            self.assertEqual(bf["native_tool_call_pct"], 100.0)

            # Area 4: RULER (Multi-Key NIAH + Variable Tracking + Warm Next-Turn)
            ru = run_suite_ruler(cli, contexts=[512], tier="core")
            self.assertEqual(ru["pass_pct"], 100.0)
            self.assertIsNotNone(ru["median_warm_next_turn_ttft_ms"])

            # Area 5: MATH-500 + GPQA Diamond
            re_s = run_suite_reasoning(
                cli,
                math_override=[{"problem": "What is 6*7?", "answer": "42", "unique_id": "m0"}],
                gpqa_override=[{"question": "Pick C.", "answer": "C"}],
            )
            self.assertEqual(re_s["pass_pct"], 100.0)

            # Area 6: Multi-Thread Concurrency Score
            mt = run_suite_multithread(cli, concurrencies=[1, 4], max_tokens=16)
            self.assertEqual(len(mt["levels"]), 2)
            self.assertIsNotNone(mt["c4_scaling_x"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
