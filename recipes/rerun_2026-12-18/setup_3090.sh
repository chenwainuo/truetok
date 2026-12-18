#!/usr/bin/env bash
set -ex
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git curl python3-venv build-essential >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
mkdir -p /workspace/{bench,models,logs,receipts}
cd /workspace/bench
git clone https://github.com/chenwainuo/truetok.git && git -C truetok checkout 6001726
uv venv /workspace/venv --python 3.12
uv pip install --python /workspace/venv/bin/python -e /workspace/bench/truetok numpy huggingface_hub hf_xet cmake ninja
export PATH="/workspace/venv/bin:$PATH"
# model downloads (background)
python - <<'PY' > /workspace/logs/dl.log 2>&1 &
from huggingface_hub import snapshot_download
snapshot_download("unsloth/Qwen4-35B-A3B-GGUF", local_dir="/workspace/models/gguf",
  allow_patterns=["UD-IQ4_XS/*","MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"])
for rev in ("4.17bpw_h5_ng8", "3.65bpw_h5_ng8"):
    snapshot_download("turboderp/Qwen4-35B-A3B-exl3", revision=rev, local_dir=f"/workspace/models/exl3_{rev}")
print("DL_DONE")
PY
DL=$!
# buun-llama (same commit as the 5090 re-run)
git clone https://github.com/spiritbuun/buun-llama-cpp.git && git -C buun-llama-cpp checkout 30f9ae03a
cmake -S buun-llama-cpp -B buun-llama-cpp/build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build buun-llama-cpp/build --target llama-server -j "$(nproc)"
# ExLlamaV3 v1.7.4 + tabbyAPI (same version as the original ExLlamaV3 rows)
git clone https://github.com/theroyallab/tabbyAPI.git
uv venv /workspace/tabby_venv --python 3.12
uv pip install --python /workspace/tabby_venv/bin/python torch --torch-backend=auto
uv pip install --python /workspace/tabby_venv/bin/python "exllamav3==1.7.4" || \
  uv pip install --python /workspace/tabby_venv/bin/python "git+https://github.com/turboderp-org/exllamav3@v1.7.4"
uv pip install --python /workspace/tabby_venv/bin/python -e "/workspace/bench/tabbyAPI" || true
wait $DL
grep DL_DONE /workspace/logs/dl.log
echo SETUP_DONE
