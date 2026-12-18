# `truetok` Protocol Specification (`v1.0.0`)

## 1. Timing Definitions
For each streaming request (`POST /v1/chat/completions`, `stream: true`, `stream_options: {"include_usage": true}`):
- **`ttfr_ms`**: Elapsed ms from request write to first `data:` SSE frame (even if empty role delta).
- **`ttft_ms`**: Elapsed ms from request write to first SSE frame containing non-empty `delta.content` or `delta.reasoning_content` / `delta.reasoning`.
- **`ttfa_ms`**: Elapsed ms from request write to first non-empty answer token outside `<think>...</think>` / `reasoning_content` (`null` if the model exhausts `max_tokens` inside thinking).
- **`decode_tps`**: `(completion_tokens - 1) / (t_end - t_first_tok)` using server-reported `usage.completion_tokens`.
- **`prefill_tps`**: `max(0, prompt_tokens - cached_tokens) / (ttft_ms / 1000.0)`.
- **`itl_p50_ms` / `itl_p95_ms` / `itl_p99_ms`**: Linear-interpolated percentiles over inter-token arrival gaps (`ms`) between consecutive non-empty SSE deltas.

## 2. Frozen Datasets (`datasets/v1.0/`)
All prompts are hashed into `dataset_sha256`. Comparing receipts across different `dataset_sha256` values is invalid.
- `parity.jsonl`: 4 prompts (`hard_prose`, `fresh_code`, `math`, `file_edit`), 256 max tokens.
- `quality.jsonl`: 24 deterministic tasks (`10` subprocess-unit-tested Python coding tasks, `8` exact-integer math tasks, `6` strict raw JSON tasks).
- `solo_regimes.jsonl`: 8 prompts across 4 orthogonal regimes (`hard_prose`, `fresh_code`, `structured_json`, `file_edit`), 512 max tokens.
- `agent_replay.jsonl`: 6-turn sequential coding-agent debugging/refactoring trace.

## 3. Conformance & Badges
- **`0-DIFF`**: Track 0A `exact_match_pct == 100.0` (spec-on SHA-256 matches spec-off SHA-256 on all parity cases).
- **`LOSSY-SPEC`**: Track 0A `exact_match_pct < 100.0` (marks receipt `conforming: false`).
- **`QUALITY-PASS` / `QUALITY-WARN`**: Track 0B pass rate `>= 80%` vs `< 80%`.
- **`CACHE-TAINTED`**: Any `cached_tokens > 0` observed on cold tracks (`Track 1` or `Track 2 cold`), marking receipt `conforming: false`.
- **Track separation (`default` vs. `custom`)**: Experimental env vars or non-default flags must be tagged `--profile custom`.

## 4. Submitting Receipts
1. Run `truetok verify receipts/<your_receipt>.json`.
2. Include exact `--engine-version` (commit SHA or tag), `--quant`, `--kv-dtype`, and `--launch-cmd`.
3. Open a PR adding your receipt under `receipts/<hw_tier>/<engine>/`. GitHub Actions verifies every receipt's `receipt_sha256` and `dataset_sha256` automatically.

## 5. Board Comparability (enforced by `truetok audit`, CI-blocking)
A sealed receipt proves what was measured, not that two rows on the same chart are comparable. Each `receipts/<board>/` directory is one chart, and every row on it must be like-for-like:
- **Same weight-quant class.** Every `model.quant` must resolve to a class in `comparability.json` (`4bit`, `sub4`, `bf16`). Speed boards rank `4bit` rows only. A run below `3.9` bpw (e.g. `EXL3-3.50bpw`, `IQ3_*`) is never ranked against 4-bit rows. Unknown formats fail CI until they are added with their real bits-per-weight.
- **Use the board's reference quant where the engine can load it.** llama.cpp-family engines (including forks) run the same GGUF as the rest of the board (`UD-Q4_K_XL` on 5090, `UD-IQ4_XS` on 3090). Engine-native formats are allowed only when they are in the same class.
- **Different configurations go in separate rows, with a written reason.** A run with a different purpose (low-VRAM, 1M context) may be published, but only through an entry in `comparability.json` `separate_rows` with a written reason. The site then shows it outside the like-for-like view, with its bpw visible.
- **Same answer budget.** All rows use the same `max_tokens` and a thinking-answer reserve (or the engine's equivalent). `truetok audit` warns when a row's empty-answer count is an outlier vs. the board median; fix the flag and re-run before publishing a quality score for that row.
- **Ask the engine author before publishing.** Before adding a third-party engine, send its author the exact `launch_cmd`, quant and KV setting, and use their recommended flags for the board's quant. Record that recommendation in the commit message.
