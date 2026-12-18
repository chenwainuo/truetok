#!/usr/bin/env bash
# buun-llama like-for-like re-run on the board reference GGUF (UD-Q4_K_XL), q8_0 KV, MTP sidecar,
# 512-token answer reserve (thinking_budget_tokens = max_tokens - 512 via reserve_proxy.py).
set -ex
B=/workspace/bench/buun-llama-cpp
M=/workspace/models/ud_q4kxl
SHA=$(git -C $B rev-parse --short HEAD)
nvidia-smi -pl 575 || true
$B/build/bin/llama-server -m $M/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -md $M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf -ngl 99 -fa on -c 140000 -ctk q8_0 -ctv q8_0 \
  --jinja --spec-type draft-mtp --alias qwen4-35b-a3b --host 127.0.0.1 --port 8081 \
  > /workspace/logs/buun_q4_server.log 2>&1 &
SRV=$!
RESERVE=512 UPSTREAM_PORT=8081 python3 /workspace/reserve_proxy.py 8080 > /workspace/logs/reserve_proxy.log 2>&1 &
PX=$!
trap "kill $SRV $PX 2>/dev/null || true" EXIT
for i in $(seq 1 360); do curl -sf http://127.0.0.1:8081/health >/dev/null && break; sleep 5; done
curl -sf http://127.0.0.1:8081/health
LAUNCH="llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -md MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf -ngl 99 -fa on -c 140000 -ctk q8_0 -ctv q8_0 --jinja --spec-type draft-mtp (+ per-request thinking_budget_tokens = max_tokens - 512, matching --thinking-answer-reserve 512)"
cd /workspace/bench/truetok
/workspace/vllm_venv/bin/python -m truetok eval \
  --url http://127.0.0.1:8080/v1 --model qwen4-35b-a3b \
  --engine buun-llama --engine-version "$SHA" \
  --engine-repo https://github.com/spiritbuun/buun-llama-cpp \
  --launch-cmd "$LAUNCH" \
  --deploy-cmd "llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL -md MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf -ngl 99 -fa on -c 140000 -ctk q8_0 -ctv q8_0 --jinja --spec-type draft-mtp" \
  --model-hf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF \
  --quant UD-Q4_K_XL --kv-dtype q8_0 --drafter mtp \
  --tier full --concurrencies 1,4 \
  --out /workspace/receipts/buun_q4_5090_2m.json
/workspace/vllm_venv/bin/python -m truetok verify /workspace/receipts/buun_q4_5090_2m.json
touch /workspace/receipts/BUUN_DONE
