"""Command-line interface for truetok (`run`, `compare`, `verify`, `audit`, `leaderboard`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from truetok import PROTOCOL_VERSION, __version__
from truetok.client import OpenAIClient
from truetok.comparability import audit_receipts, load_policy
from truetok.receipt import build_receipt, save_receipt, verify_receipt
from truetok.render import compare_receipts_markdown, render_leaderboard_html, render_leaderboard_markdown
from truetok.suites import (
    run_suite_agentic,
    run_suite_bfcl,
    run_suite_everyday,
    run_suite_humanevalplus,
    run_suite_multithread,
    run_suite_reasoning,
    run_suite_ruler,
)
from truetok.telemetry import TelemetryMonitor, probe_hardware
from truetok.tracks.track0_gate import run_track0_parity, run_track0_quality
from truetok.tracks.track1_solo import run_track1_solo
from truetok.tracks.track2_longctx import run_track2_longctx
from truetok.tracks.track3_serving import run_track3_agent_replay, run_track3_concurrency


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _cmd_run(args: argparse.Namespace) -> int:
    extra_body: Dict[str, Any] = {}
    if args.extra_body:
        extra_body = json.loads(args.extra_body)

    client = OpenAIClient(
        base_url=args.url,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout,
        extra_body=extra_body,
    )
    nospec_client: Optional[OpenAIClient] = None
    if args.nospec_url:
        nospec_client = OpenAIClient(
            base_url=args.nospec_url,
            model=args.nospec_model or args.model,
            api_key=args.api_key,
            timeout_s=args.timeout,
            extra_body=extra_body,
        )

    want_tracks = {t.strip().lower() for t in args.tracks.split(",") if t.strip()}
    if "all" in want_tracks:
        want_tracks = {"parity", "quality", "solo", "longctx", "agent", "concurrency"}

    hw = probe_hardware()
    mon = TelemetryMonitor(interval_s=0.1)
    mon.start()
    tracks: Dict[str, Any] = {}
    try:
        if "parity" in want_tracks:
            print("[truetok] Running Track 0A (Speculative Parity)...", flush=True)
            tracks["track0_parity"] = run_track0_parity(client, nospec_client, seed=args.seed)
        if "quality" in want_tracks:
            print("[truetok] Running Track 0B (Quality Smoke + Loop/Empty Audit)...", flush=True)
            tracks["track0_quality"] = run_track0_quality(
                client, max_tokens=args.quality_max_tokens, seed=args.seed, limit=args.quality_limit
            )
        if "solo" in want_tracks:
            print("[truetok] Running Track 1 (4-Regime Cold-Cache Solo Decode)...", flush=True)
            tracks["track1_solo"] = run_track1_solo(
                client,
                reps=args.reps,
                sample_temp=args.sample_temp,
                sample_top_p=args.sample_top_p,
                sample_top_k=args.sample_top_k,
                seed=args.seed,
                include_sampled=(not args.greedy_only),
            )
        if "longctx" in want_tracks:
            ctxs = _parse_int_list(args.contexts)
            print(f"[truetok] Running Track 2 (Long-Context Cold + Warm Next-Turn: {ctxs})...", flush=True)
            tracks["track2_longctx"] = run_track2_longctx(
                client,
                contexts=ctxs,
                needle_depth=args.needle_depth,
                max_decode_tokens=args.longctx_max_tokens,
                measure_warm_turn=(not args.no_warm_turn),
                seed=args.seed,
            )
        if "agent" in want_tracks:
            print("[truetok] Running Track 3A (6-Turn Coding-Agent Replay)...", flush=True)
            tracks["track3_agent"] = run_track3_agent_replay(client, seed=args.seed)
        if "concurrency" in want_tracks:
            concs = _parse_int_list(args.concurrencies)
            print(f"[truetok] Running Track 3B (Concurrent Serving: {concs})...", flush=True)
            tracks["track3_concurrency"] = run_track3_concurrency(
                client, concurrencies=concs, max_tokens=args.concurrency_max_tokens, seed=args.seed
            )
    finally:
        telemetry = mon.stop()

    receipt = build_receipt(
        hardware=hw,
        engine={
            "name": args.engine,
            "version": args.engine_version,
            "repo": args.engine_repo,
            "logo_url": args.engine_logo,
            "launch_cmd": args.launch_cmd,
            "deploy_cmd": args.deploy_cmd,
            "drafter": args.drafter,
        },
        model={
            "name": args.model,
            "hf_url": args.model_hf,
            "quant": args.quant,
            "kv_dtype": args.kv_dtype,
            "checkpoint_class": args.checkpoint_class,
        },
        profile=args.profile,
        tracks=tracks,
        telemetry=telemetry,
    )
    out_path = Path(args.out)
    save_receipt(receipt, out_path)
    conf = receipt["conformance"]
    print(
        f"[truetok] Saved sealed receipt -> {out_path} "
        f"(sha256={receipt['receipt_sha256'][:12]}, conforming={conf['conforming']}, badges={conf['badges']})",
        flush=True,
    )
    for w in conf["warnings"]:
        print(f"  WARN: {w}", flush=True)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    extra_body: Dict[str, Any] = json.loads(args.extra_body) if args.extra_body else {}
    client = OpenAIClient(
        base_url=args.url,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout,
        extra_body=extra_body,
    )
    nospec_client: Optional[OpenAIClient] = None
    if args.nospec_url:
        nospec_client = OpenAIClient(
            base_url=args.nospec_url,
            model=args.nospec_model or args.model,
            api_key=args.api_key,
            timeout_s=args.timeout,
            extra_body=extra_body,
        )

    want = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    if "all" in want:
        want = {"agentic", "humanevalplus", "bfcl", "ruler", "reasoning", "everyday", "multithread"}
        if nospec_client is not None:
            want.add("parity")

    hw = probe_hardware()
    mon = TelemetryMonitor(interval_s=0.1)
    mon.start()
    tracks: Dict[str, Any] = {}
    try:
        if "parity" in want and nospec_client is not None:
            print("[truetok] Suite 0: Speculative Parity (0-DIFF check)...", flush=True)
            tracks["track0_parity"] = run_track0_parity(client, nospec_client, seed=args.seed)
        if "agentic" in want:
            print(f"[truetok] Suite 1: Agentic Coding + Tools (tier={args.tier}, Thinking ON)...", flush=True)
            tracks["agentic_swe"] = run_suite_agentic(
                client, tier=args.tier, limit=args.agentic_limit,
                max_turns=args.max_turns, max_tokens_per_turn=args.max_tokens,
                temperature=args.temperature, top_p=args.top_p, seed=args.seed,
            )
        if "humanevalplus" in want:
            print(f"[truetok] Suite 2: EvalPlus HumanEval+ (tier={args.tier}, Thinking ON)...", flush=True)
            tracks["humanevalplus"] = run_suite_humanevalplus(
                client, tier=args.tier, limit=args.humaneval_limit,
                max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p, seed=args.seed,
            )
        if "bfcl" in want:
            print(f"[truetok] Suite 3: BFCL v3 Tool Calling (tier={args.tier})...", flush=True)
            tracks["bfcl_v3"] = run_suite_bfcl(
                client, tier=args.tier, limit=args.bfcl_limit,
                max_tokens=min(args.max_tokens, 1536), temperature=args.temperature, top_p=args.top_p, seed=args.seed,
            )
        if "ruler" in want:
            ctxs = _parse_int_list(args.contexts)
            print(f"[truetok] Suite 4: NVIDIA RULER Long Context + Warm Next-Turn ({ctxs})...", flush=True)
            tracks["ruler"] = run_suite_ruler(
                client, contexts=ctxs, tier=args.tier, max_tokens=512,
                measure_warm_turn=(not args.no_warm_turn), seed=args.seed,
            )
        if "reasoning" in want:
            print(f"[truetok] Suite 5: MATH-500 + GPQA Diamond (tier={args.tier}, Thinking ON)...", flush=True)
            tracks["reasoning"] = run_suite_reasoning(
                client, tier=args.tier, math_limit=args.math_limit, gpqa_limit=args.gpqa_limit,
                max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p, seed=args.seed,
            )
        if "everyday" in want:
            print(f"[truetok] Suite 6: Everyday Writing & Knowledge (IFEval + MMLU-Pro Non-STEM, tier={args.tier})...", flush=True)
            tracks["everyday"] = run_suite_everyday(
                client, tier=args.tier, ifeval_limit=args.ifeval_limit, mmlu_limit=args.mmlu_limit,
                max_tokens=min(args.max_tokens, 2048), temperature=args.temperature, top_p=args.top_p, seed=args.seed,
            )
        if "multithread" in want:
            concs = _parse_int_list(args.concurrencies)
            print(f"[truetok] Suite 7: Multi-Thread Concurrent Serving ({concs})...", flush=True)
            tracks["multithread"] = run_suite_multithread(
                client, concurrencies=concs, max_tokens=256, seed=args.seed,
            )
    finally:
        telemetry = mon.stop()

    receipt = build_receipt(
        hardware=hw,
        engine={
            "name": args.engine,
            "version": args.engine_version,
            "repo": args.engine_repo,
            "logo_url": args.engine_logo,
            "launch_cmd": args.launch_cmd,
            "deploy_cmd": args.deploy_cmd,
            "drafter": args.drafter,
        },
        model={
            "name": args.model,
            "hf_url": args.model_hf,
            "quant": args.quant,
            "kv_dtype": args.kv_dtype,
            "checkpoint_class": args.checkpoint_class,
        },
        profile=args.profile,
        tracks=tracks,
        telemetry=telemetry,
    )
    out_path = Path(args.out)
    save_receipt(receipt, out_path)
    conf = receipt["conformance"]
    print(
        f"[truetok] Saved sealed eval receipt -> {out_path} "
        f"(sha256={receipt['receipt_sha256'][:12]}, conforming={conf['conforming']}, badges={conf['badges']})",
        flush=True,
    )
    for w in conf["warnings"]:
        print(f"  WARN: {w}", flush=True)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    b = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    md = compare_receipts_markdown(a, b)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"[truetok] Wrote comparison -> {args.out}")
    else:
        print(md)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    paths: List[Path] = []
    for raw in args.paths:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.rglob("*.json")))
        else:
            paths.append(p)
    if not paths:
        print("No receipt files found.", file=sys.stderr)
        return 1
    bad = 0
    for p in paths:
        ok, errs = verify_receipt(p)
        if ok:
            print(f"OK   {p}")
        else:
            bad += 1
            print(f"FAIL {p}: {'; '.join(errs)}", file=sys.stderr)
    return 1 if bad else 0


def _cmd_audit(args: argparse.Namespace) -> int:
    policy = load_policy(Path(args.policy) if args.policy else None)
    errors, warnings = audit_receipts(Path(args.receipts_dir), policy)
    for w in warnings:
        print(f"WARN {w}")
    for e in errors:
        print(f"FAIL {e}", file=sys.stderr)
    print(f"[truetok] audit: {len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    root = Path(args.receipts_dir)
    items: List[tuple[str, Dict[str, Any]]] = []
    for p in sorted(root.rglob("*.json")):
        ok, _ = verify_receipt(p)
        if not ok and not args.allow_unverified:
            continue
        items.append((str(p), json.loads(p.read_text(encoding="utf-8"))))
    if args.html:
        Path(args.html).write_text(render_leaderboard_html(items), encoding="utf-8")
        print(f"[truetok] Rendered HTML leaderboard ({len(items)} receipts) -> {args.html}")
    if args.md or not args.html:
        md = render_leaderboard_markdown(items)
        if args.md:
            Path(args.md).write_text(md, encoding="utf-8")
            print(f"[truetok] Rendered Markdown leaderboard ({len(items)} receipts) -> {args.md}")
        else:
            print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="truetok",
        description=f"truetok v{__version__} (protocol {PROTOCOL_VERSION}) — Honest, verifiable LLM kernel & engine benchmark",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run benchmark tracks against an OpenAI-compatible engine and save receipt.json")
    r.add_argument("--url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080/v1)")
    r.add_argument("--model", required=True, help="Model ID exposed by the server")
    r.add_argument("--api-key", default="", help="Optional Bearer API key")
    r.add_argument("--engine", default="unknown", help="Engine name (e.g. qwen4_fast, strata, llama.cpp, basalt, vllm, omlx)")
    r.add_argument("--engine-version", default="unknown", help="Exact git commit SHA or release tag")
    r.add_argument("--engine-repo", default="", help="Engine repository URL")
    r.add_argument("--engine-logo", default="", help="Optional engine logo URL or asset path")
    r.add_argument("--launch-cmd", default="", help="Exact reproducible launch command")
    r.add_argument("--deploy-cmd", default="", help="One-line install/deploy command")
    r.add_argument("--model-hf", default="", help="HuggingFace model/weights URL")
    r.add_argument("--drafter", default="none", help="Speculative drafter type (none, dflash2, mtp, ngram, etc.)")
    r.add_argument("--quant", default="unknown", help="Quantization format & bpw (e.g. NVFP4, UD-Q4_K_XL, GSQ-RCO-IQ3_XXS)")
    r.add_argument("--kv-dtype", default="unknown", help="KV cache dtype (bf16, fp8, int8, int4, q4_0)")
    r.add_argument("--checkpoint-class", choices=("base", "finetune"), default="base")
    r.add_argument("--profile", choices=("default", "custom"), default="default", help="Track separation: default flags vs custom/experimental tuning")
    r.add_argument("--nospec-url", default="", help="Optional spec-off endpoint URL for Track 0A 0-DIFF parity check")
    r.add_argument("--nospec-model", default="", help="Optional model ID for --nospec-url")
    r.add_argument("--tracks", default="all", help="Comma-separated tracks: all | parity,quality,solo,longctx,agent,concurrency")
    r.add_argument("--reps", type=int, default=2, help="Repetitions per prompt in Track 1")
    r.add_argument("--contexts", default="4096,32768", help="Comma-separated context lengths for Track 2")
    r.add_argument("--needle-depth", type=float, default=0.5, help="Needle position fraction in Track 2 (0.05..0.95)")
    r.add_argument("--longctx-max-tokens", type=int, default=128)
    r.add_argument("--no-warm-turn", action="store_true", help="Skip the labeled warm next-turn arm in Track 2")
    r.add_argument("--concurrencies", default="1,4", help="Comma-separated concurrency levels for Track 3B")
    r.add_argument("--concurrency-max-tokens", type=int, default=128)
    r.add_argument("--quality-max-tokens", type=int, default=512)
    r.add_argument("--quality-limit", type=int, default=0, help="Optional cap on number of Track 0B tasks (0 = all 24)")
    r.add_argument("--sample-temp", type=float, default=0.7)
    r.add_argument("--sample-top-p", type=float, default=0.95)
    r.add_argument("--sample-top-k", type=int, default=20)
    r.add_argument("--greedy-only", action="store_true", help="Skip sampled arm in Track 1")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--timeout", type=float, default=300.0)
    r.add_argument("--extra-body", default="", help="Optional JSON object merged into chat completion requests")
    r.add_argument("--out", default="receipt.json", help="Output path for sealed receipt.json")
    r.set_defaults(func=_cmd_run)

    e = sub.add_parser("eval", help="Run official frontier benchmarks (Quality x Speed x Multi-Thread) with sandboxed tools & thinking ON")
    e.add_argument("--url", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--api-key", default="")
    e.add_argument("--engine", default="unknown")
    e.add_argument("--engine-version", default="unknown")
    e.add_argument("--engine-repo", default="")
    e.add_argument("--engine-logo", default="")
    e.add_argument("--launch-cmd", default="")
    e.add_argument("--deploy-cmd", default="")
    e.add_argument("--model-hf", default="")
    e.add_argument("--drafter", default="none")
    e.add_argument("--quant", default="unknown")
    e.add_argument("--kv-dtype", default="unknown")
    e.add_argument("--checkpoint-class", choices=("base", "finetune"), default="base")
    e.add_argument("--profile", choices=("default", "custom"), default="default")
    e.add_argument("--tier", choices=("core", "full"), default="core", help="core (~25 min / ~150 tasks) or full (finalist release)")
    e.add_argument("--suites", default="all", help="all | agentic,humanevalplus,bfcl,ruler,reasoning,everyday,multithread,parity")
    e.add_argument("--nospec-url", default="")
    e.add_argument("--nospec-model", default="")
    e.add_argument("--contexts", default="32768,131072", help="Long-context depths for RULER")
    e.add_argument("--no-warm-turn", action="store_true")
    e.add_argument("--concurrencies", default="1,4,8", help="Multi-thread concurrency levels")
    e.add_argument("--max-turns", type=int, default=8)
    e.add_argument("--max-tokens", type=int, default=3072)
    e.add_argument("--temperature", type=float, default=0.0)
    e.add_argument("--top-p", type=float, default=1.0)
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--agentic-limit", type=int, default=0)
    e.add_argument("--humaneval-limit", type=int, default=0)
    e.add_argument("--bfcl-limit", type=int, default=0)
    e.add_argument("--math-limit", type=int, default=0)
    e.add_argument("--gpqa-limit", type=int, default=0)
    e.add_argument("--ifeval-limit", type=int, default=0)
    e.add_argument("--mmlu-limit", type=int, default=0)
    e.add_argument("--timeout", type=float, default=300.0)
    e.add_argument("--extra-body", default="")
    e.add_argument("--out", default="receipt_eval.json")
    e.set_defaults(func=_cmd_eval)

    c = sub.add_parser("compare", help="Diff two receipts side-by-side with kernel noise-filter attribution")
    c.add_argument("baseline", help="Baseline receipt.json (A)")
    c.add_argument("candidate", help="Candidate receipt.json (B)")
    c.add_argument("--out", default="", help="Optional output Markdown file")
    c.set_defaults(func=_cmd_compare)

    v = sub.add_parser("verify", help="Verify SHA-256 seal and dataset hash of receipt.json file(s)")
    v.add_argument("paths", nargs="+", help="Receipt file(s) or directories")
    v.set_defaults(func=_cmd_verify)

    au = sub.add_parser("audit", help="Check that every board compares like-for-like quants (see comparability.json)")
    au.add_argument("receipts_dir", help="receipts/ root (one sub-directory per board)")
    au.add_argument("--policy", default="", help="Path to comparability.json (default: repo root)")
    au.set_defaults(func=_cmd_audit)

    lb = sub.add_parser("leaderboard", help="Render Markdown and/or static HTML leaderboard from receipts/")
    lb.add_argument("receipts_dir", help="Directory containing verified receipt.json files")
    lb.add_argument("--md", default="", help="Write Markdown leaderboard to file")
    lb.add_argument("--html", default="", help="Write static HTML leaderboard to file")
    lb.add_argument("--allow-unverified", action="store_true")
    lb.set_defaults(func=_cmd_leaderboard)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))
