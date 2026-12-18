"""Board-level comparability audit.

A sealed receipt proves *what* was measured; it cannot prove that two receipts on
the same chart were measured under comparable conditions. This module checks that
every row on a board shares the board's weight-quant class (e.g. no 3.25 bpw run
ranked on speed against ~4.5 bpw runs), unless the row is explicitly declared a
separate row in comparability.json with a written reason.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_POLICY = Path(__file__).resolve().parent.parent / "comparability.json"


def load_policy(path: Optional[Path] = None) -> Dict[str, Any]:
    return json.loads(Path(path or DEFAULT_POLICY).read_text(encoding="utf-8"))


def classify_quant(quant: str, policy: Dict[str, Any]) -> Tuple[Optional[str], Optional[float], Optional[str]]:
    """Return (class, bpw_if_known, unverified_note). class is None for unknown formats."""
    q = (quant or "").strip()
    for rule in policy["quant_formats"]:
        m = re.search(rule["match"], q, flags=re.IGNORECASE)
        if not m:
            continue
        if rule["class"] == "from_bpw":
            bpw = float(m.group(1))
            return ("sub4" if bpw < float(policy["sub4_below_bpw"]) else "4bit"), bpw, None
        return rule["class"], None, rule.get("unverified")
    return None, None, None


def board_of(receipt_path: Path, receipts_root: Path) -> str:
    rel = receipt_path.resolve().relative_to(receipts_root.resolve())
    return rel.parts[0] if len(rel.parts) > 1 else ""


def _empty_answers(rec: Dict[str, Any]) -> int:
    total = 0
    for st in (rec.get("tracks") or {}).values():
        if isinstance(st, dict):
            total += int(st.get("empty_answer_count", 0) or 0)
    return total


def audit_receipts(receipts_root: Path, policy: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (errors, warnings). Errors fail CI; warnings are printed for the reviewer."""
    errors: List[str] = []
    warnings: List[str] = []
    separate = policy.get("separate_rows", {})
    kv8 = {k.lower() for k in policy.get("kv_8bit", [])}
    outlier = policy.get("empty_answer_outlier", {})

    boards: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for p in sorted(receipts_root.rglob("*.json")):
        board = board_of(p, receipts_root)
        key = f"{board}/{p.name}" if board else p.name
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # verify_receipt reports this too
            errors.append(f"{key}: unreadable JSON ({e})")
            continue
        boards.setdefault(board, []).append((key, rec))

    for key in separate:
        if not (receipts_root / key).exists():
            errors.append(f"comparability.json separate_rows lists '{key}', which does not exist.")

    for board, items in boards.items():
        want = policy["board_class"].get(board, policy["board_class"]["*"])
        main_rows: List[Tuple[str, Dict[str, Any]]] = []
        for key, rec in items:
            model = rec.get("model") or {}
            quant = str(model.get("quant", ""))
            cls, bpw, unverified = classify_quant(quant, policy)
            if cls is None:
                errors.append(
                    f"{key}: quant '{quant}' is not in comparability.json quant_formats. "
                    "Add it with its real bits-per-weight class before publishing."
                )
                continue
            if unverified:
                warnings.append(f"{key}: quant '{quant}' class is unverified: {unverified}")
            if cls != want:
                if key not in separate:
                    bpw_s = f" ({bpw} bpw)" if bpw is not None else ""
                    errors.append(
                        f"{key}: quant '{quant}'{bpw_s} is class '{cls}' but board '{board}' compares '{want}'. "
                        "Re-run at the board's quant, or declare it in comparability.json separate_rows with a reason."
                    )
                continue
            if key in separate:
                continue
            main_rows.append((key, rec))
            kv = str(model.get("kv_dtype", "")).lower()
            if want == "4bit" and kv and kv not in kv8 and kv not in ("nvfp4",):
                warnings.append(f"{key}: KV cache '{kv}' differs from the board's 8-bit KV norm; note it on the chart.")
            tel = rec.get("telemetry") or {}
            vram = tel.get("loaded_vram_mib")
            if isinstance(vram, (int, float)) and 0 <= vram < 1024:
                warnings.append(f"{key}: telemetry.loaded_vram_mib={vram} looks broken (<1 GiB).")

        if main_rows and outlier:
            counts = [_empty_answers(r) for _, r in main_rows]
            med = median(counts)
            if med <= outlier.get("board_median_max", 5):
                for (key, _), c in zip(main_rows, counts):
                    if c >= outlier.get("min_count", 25):
                        warnings.append(
                            f"{key}: {c} empty answers vs board median {med:g}; likely a thinking-budget/flag "
                            "mismatch (e.g. no answer reserve). Quality score is not comparable until re-run."
                        )
    return errors, warnings
