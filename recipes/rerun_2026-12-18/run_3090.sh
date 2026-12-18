#!/usr/bin/env bash
# 3090 re-runs, in order:
#  1. calib_exl3_365_core : ExLlamaV3 3.65bpw core, IDENTICAL to the original rtx3090 receipt (no reserve) -> rig calibration
#  2. exl3_417_core       : ExLlamaV3 4.17bpw core  (+512 answer reserve)  -> replaces rtx3090/exl3_3090_365bpw
#  3. exl3_417_2m         : ExLlamaV3 4.17bpw full  (+512 answer reserve)  -> replaces rtx3090_2m/exl3_3090_2m
#  4. buun_iq4xs_2m       : buun-llama UD-IQ4_XS full (+512 answer reserve) -> replaces rtx3090_2m/buun_exl3_kfc_3090_2m
set -x
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
W=/workspace; TT=$W/bench/truetok; PY=$W/venv/bin/python
nvidia-smi -pl 370 || true
wait_up() { for i in $(seq 1 720); do curl -sf "$1" >/dev/null && return 0; sleep 5; done; return 1; }
stop_all() { pkill -f "tabbyAPI/main.py" ; pkill -f llama-server ; pkill -f reserve_proxy.py ; sleep 10; }

tabby_up() {  # $1 = revision dir name
  cat > $W/bench/tabbyAPI/config.yml <<CFG
network:
  host: 127.0.0.1
  port: 5000
  disable_auth: true
model:
  model_dir: $W/models
  model_name: exl3_$1
  max_seq_len: 140288
  cache_size: 140288
  cache_mode: Q8
draft_model:
  draft_mode: mtp
CFG
  (cd $W/bench/tabbyAPI && nohup $W/tabby_venv/bin/python main.py > $W/logs/tabby_$1.log 2>&1 &)
  wait_up http://127.0.0.1:5000/v1/models
}

exl3_eval() {  # $1 rev  $2 tier  $3 url  $4 out  $5 reserve-note
  $PY -m truetok eval --url "$3" --model Qwen4-35B-A3B \
    --engine ExLlamaV3 --engine-version v1.7.4 --engine-repo https://github.com/turboderp-org/exllamav3 \
    --launch-cmd "tabbyAPI main.py (exllamav3 v1.7.4, $1, cache_mode=Q8, draft_mode=mtp, max_seq_len=140288)$5" \
    --deploy-cmd "tabbyAPI (ExLlamaV3 v1.7.4) --model turboderp/Qwen4-35B-A3B-exl3@$1 --cache-mode Q8 --draft-mode mtp --max-seq-len 140288" \
    --model-hf https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3 \
    --quant "EXL3-$(echo $1 | cut -d_ -f1)" --kv-dtype q8 --drafter mtp \
    --tier "$2" --concurrencies 1,4 --out "$4"
  $PY -m truetok verify "$4"
}
RES=" (+ per-request reasoning_budget_tokens = max_tokens - 512, matching --thinking-answer-reserve 512)"

cd $TT
# 1. calibration (no proxy, exactly as before)
stop_all; tabby_up 3.65bpw_h5_ng8
exl3_eval 3.65bpw_h5_ng8 core http://127.0.0.1:5000/v1 $W/receipts/calib_exl3_365_core.json ""
touch $W/receipts/STEP1_DONE
# 2-3. ExLlamaV3 4.17 with reserve
stop_all; tabby_up 4.17bpw_h5_ng8
(RESERVE=512 UPSTREAM_PORT=5000 BUDGET_FIELD=reasoning_budget_tokens nohup python3 $W/reserve_proxy.py 8080 > $W/logs/proxy_exl3.log 2>&1 &)
wait_up http://127.0.0.1:8080/v1/models
exl3_eval 4.17bpw_h5_ng8 core http://127.0.0.1:8080/v1 $W/receipts/exl3_417_3090_core.json "$RES"
touch $W/receipts/STEP2_DONE
exl3_eval 4.17bpw_h5_ng8 full http://127.0.0.1:8080/v1 $W/receipts/exl3_417_3090_2m.json "$RES"
touch $W/receipts/STEP3_DONE
# 4. buun-llama UD-IQ4_XS with reserve
stop_all
B=$W/bench/buun-llama-cpp; M=$W/models/gguf
nohup $B/build/bin/llama-server -m $M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -md $M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf -ngl 99 -fa on -c 140000 -ctk q8_0 -ctv q8_0 \
  --jinja --spec-type draft-mtp --alias qwen4-35b-a3b --host 127.0.0.1 --port 8081 > $W/logs/buun_iq4xs_server.log 2>&1 &
wait_up http://127.0.0.1:8081/health
(RESERVE=512 UPSTREAM_PORT=8081 BUDGET_FIELD=reasoning_budget_tokens nohup python3 $W/reserve_proxy.py 8080 > $W/logs/proxy_buun.log 2>&1 &)
wait_up http://127.0.0.1:8080/health
$PY -m truetok eval --url http://127.0.0.1:8080/v1 --model qwen4-35b-a3b \
  --engine buun-llama --engine-version "$(git -C $B rev-parse --short HEAD)" \
  --engine-repo https://github.com/spiritbuun/buun-llama-cpp \
  --launch-cmd "llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -md MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf -ngl 99 -fa on -c 140000 -ctk q8_0 -ctv q8_0 --jinja --spec-type draft-mtp$RES" \
  --deploy-cmd "llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS -md MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf -ngl 99 -fa on -c 140000 -ctk q8_0 -ctv q8_0 --jinja --spec-type draft-mtp" \
  --model-hf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF \
  --quant UD-IQ4_XS --kv-dtype q8_0 --drafter mtp --tier full --concurrencies 1,4 \
  --out $W/receipts/buun_iq4xs_3090_2m.json
$PY -m truetok verify $W/receipts/buun_iq4xs_3090_2m.json
stop_all
touch $W/receipts/ALL_DONE
